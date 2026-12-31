"""VLA-JEPA LIBERO server preserving official chunking and min/max transforms."""
import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import http
from pathlib import Path
import sys

if __package__ in (None, ''):
    directory = Path(__file__).resolve().parent
    sys.path[:] = [x for x in sys.path if Path(x or '.').resolve() != directory]


def libero_actions(normalized, stats):
    import numpy as np
    a = np.asarray(normalized, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 7 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Expected finite VLA-JEPA action chunk (H,7)')
    low, high = np.asarray(stats['min']), np.asarray(stats['max'])
    mask = np.asarray(stats.get('mask', [True]*7), dtype=bool)
    if low.shape != (7,) or high.shape != (7,) or mask.shape != (7,):
        raise ValueError('LIBERO requires seven-dimensional action statistics')
    if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(high < low):
        raise ValueError('Invalid action statistics')
    a = np.clip(a, -1, 1)
    a[:, 6] = np.where(a[:, 6] < .5, 0, 1)
    a = np.where(mask, .5 * (a + 1) * (high - low) + low, a)
    a[:, 6] = 1 - 2 * (a[:, 6] > .5)
    return a.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vlajepa-root', type=Path, required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--model-file', required=True)
    p.add_argument('--client-src', required=True)
    p.add_argument('--unnorm-key')
    p.add_argument('--base-vlm', required=True)
    p.add_argument('--vjepa-encoder', required=True)
    p.add_argument('--port', type=int, default=8769)
    args = p.parse_args()
    sys.path[:0] = [str(args.vlajepa_root), args.client_src]
    import numpy as np
    import torch
    import cv2
    from PIL import Image
    from openpi_client import msgpack_numpy as codec
    from websockets.asyncio.server import serve
    from starVLA.model.framework.base_framework import baseframework
    from starVLA.model.tools import read_mode_config
    config, norm = read_mode_config(Path(args.model_file))
    key = args.unnorm_key
    if key is None:
        if len(norm) != 1:
            raise ValueError(f'Set --unnorm-key from {list(norm)}')
        key = next(iter(norm))
    stats = norm[key]['action']
    chunk_size = int(config['framework']['action_model']['future_action_window_size']) + 1
    model = baseframework.from_pretrained(args.model_file, base_vlm=args.base_vlm,
                                         vjepa_encoder=args.vjepa_encoder).to(torch.bfloat16).to('cuda').eval()
    executor = ThreadPoolExecutor(max_workers=1)

    def infer(request, queue):
        if not queue:
            state = np.asarray(request['observation/state'], dtype=np.float32)
            if state.shape != (8,) or not np.isfinite(state).all():
                raise ValueError('Expected finite LIBERO state (8,)')
            images = []
            for field in ('observation/image', 'observation/wrist_image'):
                frame = np.asarray(request[field])
                if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
                    raise ValueError('Expected uint8 HWC RGB images')
                images.append(Image.fromarray(cv2.resize(frame, (224,224), interpolation=cv2.INTER_AREA)))
            with torch.inference_mode():
                result = model.predict_action(batch_images=[images], instructions=[request['prompt']],
                    state=[state[None]], unnorm_key=key, do_sample=False, use_ddim=True, num_ddim_steps=10)
            raw = np.asarray(result['normalized_actions'])
            if raw.shape != (1, chunk_size, 7):
                raise ValueError(f'Checkpoint action shape mismatch: {raw.shape}')
            queue.extend(libero_actions(raw[0], stats))
        return {'actions': np.asarray([queue.popleft()])}

    async def handler(ws):
        queue = deque()
        await ws.send(codec.packb(dict(model='vlajepa_libero', checkpoint=str(Path(args.checkpoint).resolve()))))
        async for payload in ws:
            try:
                reply = await asyncio.get_running_loop().run_in_executor(executor, infer, codec.unpackb(payload), queue)
                await ws.send(codec.packb(reply))
            except Exception as exc:
                await ws.send(f'{type(exc).__name__}: {exc}')
                await ws.close(code=1011)
                return

    def health(connection, request):
        if request.path == '/healthz':
            return connection.respond(http.HTTPStatus.OK, 'OK\n')

    async def run():
        async with serve(handler, '127.0.0.1', args.port, compression=None, max_size=None, process_request=health):
            await asyncio.Future()
    try:
        asyncio.run(run())
    finally:
        executor.shutdown()


if __name__ == '__main__':
    main()
