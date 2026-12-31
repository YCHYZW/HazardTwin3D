"""WoG-A Bridge server, using physical-unit actions and per-episode ensembles."""
import argparse
import base64
from collections import OrderedDict
import io
from pathlib import Path
import sys

if __package__ in (None, ''):
    directory = Path(__file__).resolve().parent
    sys.path[:] = [x for x in sys.path if Path(x or '.').resolve() != directory]
    sys.path.insert(0, str(directory.parent))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wog-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--model-file', required=True)
    p.add_argument('--port', type=int, default=8770)
    args = p.parse_args()
    sys.path.insert(0, str(args.wog_root))
    import numpy as np
    import torch
    from PIL import Image
    from vla import load_vla
    from deploy.adaptive_ensemble import AdaptiveEnsembler
    from hazardtwin3d.evaluation.serve_openvla import handler_for, ThreadingHTTPServer, checkpoint_stats
    checkpoint_stats(args.checkpoint, 'bridge_orig')
    model = load_vla(args.model_file, load_for_training=False, action_model_type='DiT-L',
                     future_action_window_size=15, action_dim=7)
    model.vlm = model.vlm.to(torch.bfloat16)
    model = model.to('cuda').eval()
    sessions = OrderedDict()

    def infer(payload):
        session = payload['session_id']
        if session not in sessions:
            sessions[session] = AdaptiveEnsembler(7, .1)
        sessions.move_to_end(session)
        while len(sessions) > 32:
            sessions.popitem(last=False)
        frame = Image.open(io.BytesIO(base64.b64decode(payload['image'], validate=True))).convert('RGB')
        with torch.inference_mode():
            actions, _ = model.predict_action(image=frame, instruction=payload['prompt'],
                                               unnorm_key='bridge_orig', do_sample=False)
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < 7 or not np.isfinite(actions).all():
            raise ValueError('Expected finite WoG action chunk (H>=7,7)')
        action = sessions[session].ensemble_action(actions)
        # HTTP client expects openness [0,1], then maps it to Panda gripper [-1,1].
        action[6] = float(action[6] > .5)
        return {'action': action.tolist()}

    metadata = dict(model='wog_bridge', checkpoint=str(args.checkpoint.resolve()), unnorm_key='bridge_orig')
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(infer, metadata)) as server:
        print('WoG Bridge ready', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
