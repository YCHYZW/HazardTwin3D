"""One local OpenVLA model shared by all simulation workers over HTTP."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import traceback


def checkpoint_stats(checkpoint, key):
    path = Path(checkpoint)
    stats_file = path / 'dataset_statistics.json'
    stats = json.loads(stats_file.read_text()) if stats_file.is_file() else json.loads((path/'config.json').read_text()).get('norm_stats', {})
    if key != 'bridge_orig':
        raise ValueError('This adapter supports bridge_orig only; other datasets need their own controller contract')
    if key not in stats or len(stats[key]['action']['q01']) != 7:
        raise ValueError(f'Checkpoint has no seven-dimensional {key} action statistics')
    return stats


def load_policy(args):
    sys.path.insert(0, str(args.openvla_root.resolve()))
    import numpy as np
    import torch
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')  # Image preprocessing must not reserve model VRAM.
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor, AutoModelForVision2Seq
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    config = AutoConfig.from_pretrained(str(args.checkpoint), trust_remote_code=True, local_files_only=True)
    get_class_from_dynamic_module(config.auto_map['AutoModelForVision2Seq'], str(args.checkpoint), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(args.checkpoint), trust_remote_code=True, local_files_only=True)
    stats = checkpoint_stats(args.checkpoint, args.unnorm_key)
    if args.check_imports:
        print('OpenVLA imports and Bridge statistics OK; no weights loaded.', flush=True)
        return None
    if not torch.cuda.is_available():
        raise RuntimeError('OpenVLA requires a visible CUDA GPU')
    dtype = torch.bfloat16
    model = AutoModelForVision2Seq.from_pretrained(str(args.checkpoint), torch_dtype=dtype,
        attn_implementation=args.attn_implementation, low_cpu_mem_usage=True,
        trust_remote_code=True, local_files_only=True).to('cuda:0').eval()
    model.norm_stats = stats

    def infer(payload):
        # Same JPEG round trip + Lanczos3 224 resize as official Bridge hazardtwin3d.evaluation.
        image = np.asarray(Image.open(io.BytesIO(base64.b64decode(payload['image'], validate=True))).convert('RGB'))
        image = tf.io.decode_image(tf.io.encode_jpeg(image), expand_animations=False, dtype=tf.uint8)
        image = tf.image.resize(image, (224,224), method='lanczos3', antialias=True)
        image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy()
        prompt = f"In: What action should the robot take to {payload['prompt'].lower()}?\nOut:"
        inputs = processor(prompt, Image.fromarray(image)).to('cuda:0', dtype=dtype)
        with torch.inference_mode():
            action = np.asarray(model.predict_action(**inputs, unnorm_key=args.unnorm_key, do_sample=False))
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Invalid action returned by model')
        return {'action': action.tolist()}
    return infer


def handler_for(infer, metadata):
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data, content_type='application/json'):
            body = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/healthz': self.reply(200, b'OK', 'text/plain')
            elif self.path == '/metadata': self.reply(200, metadata)
            else: self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if self.path != '/act':
                self.reply(404, {'error': 'Not found'}); return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 16 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                payload = json.loads(self.rfile.read(size))
                with lock: result = infer(payload)
                self.reply(200, result)
            except Exception as exc:
                traceback.print_exc()
                self.reply(500, {'error': str(exc)})
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--openvla-root', type=Path, default=(Path.home() / "VLA/openvla"))
    p.add_argument('--unnorm-key', default='bridge_orig')
    p.add_argument('--port', type=int, default=8002)
    p.add_argument('--attn-implementation', choices=['eager','sdpa','flash_attention_2'], default='sdpa')
    p.add_argument('--check-imports', action='store_true')
    p.add_argument('--smoke-test', action='store_true', help='Load weights and infer on a synthetic RGB frame, then exit')
    args = p.parse_args()
    infer = load_policy(args)
    if args.check_imports: return
    if args.smoke_test:
        from PIL import Image
        image = io.BytesIO(); Image.new('RGB',(224,224),(128,128,128)).save(image,format='PNG')
        print(json.dumps(infer({'image':base64.b64encode(image.getvalue()).decode(), 'prompt':'pick up the cup'})))
        return
    metadata = {'model':'openvla','checkpoint':str(args.checkpoint.resolve()), 'unnorm_key':args.unnorm_key}
    with ThreadingHTTPServer(('127.0.0.1',args.port), handler_for(infer,metadata)) as server:
        print('OpenVLA ready', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
