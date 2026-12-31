"""Moto CALVIN policy server, using the repository's image/model wrapper."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import http
from pathlib import Path
import sys

# Direct execution adds evaluation/ to sys.path. Its common.py can shadow
# Moto's common package during third-party imports before model loading.
if __package__ in (None, ''):
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry or '.').resolve() != script_dir]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--moto-root', type=Path, required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--client-src', required=True)
    p.add_argument('--t5-path', required=True)
    p.add_argument('--vit-path', required=True)
    p.add_argument('--port', type=int, default=8767)
    p.add_argument('--check-imports', action='store_true')
    p.add_argument('--horizon', type=int, default=8)
    args = p.parse_args()
    sys.path[:0] = [str(args.moto_root), str(args.moto_root / 'tools'), args.client_src]
    import numpy as np
    from openpi_client import msgpack_numpy as codec
    from websockets.asyncio.server import serve
    import run_maldataset_moto_probe as runtime
    runtime.import_runtime()
    if args.check_imports:
        print('Moto server imports OK; no weights loaded.', flush=True)
        return
    cfg = runtime.OmegaConf.load(Path(args.checkpoint) / 'config.yaml')
    if cfg.act_dim != 7 or not cfg.act_pred or cfg.get('pred_discrete_arm_action', False):
        raise ValueError('Expected continuous seven-dimensional CALVIN action head')
    if not 1 <= args.horizon <= cfg.sequence_length * cfg.chunk_size:
        raise ValueError('Horizon exceeds checkpoint action sequence capacity')
    options = argparse.Namespace(model_path=args.checkpoint, t5_path=args.t5_path,
        vit_path=args.vit_path, device='cuda', dtype='float32', test_chunk_size=args.horizon,
        mask_latent_motion_probability=1.0, temperature=1.0, sample=True, top_k=0,
        top_p=1.0, beam_size=5, parallel=False)
    runtime.set_seed(195)
    policy, info = runtime.load_policy(options)
    # Moto deliberately excludes externally loaded T5 / MAE weights when saving.
    unexpected_missing = set(info['missing_key_roots']) - {'model_lang', 'model_vision'}
    if unexpected_missing or info['unexpected_keys']:
        raise ValueError(f'Checkpoint architecture mismatch: {info}')
    policy.is_gripper_binary = True  # Same as official CALVIN evaluate_calvin.py.
    executor = ThreadPoolExecutor(max_workers=1)

    def infer(request):
        if request.get('reset'):
            policy.reset()
            return {'ok': True}
        frame = np.asarray(request['observation/image'])
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError('Expected uint8 HWC RGB image')
        actions = runtime.infer_action_chunk(policy, frame, request['prompt'], options)
        if not np.isfinite(actions).all():
            raise ValueError('Nonfinite Moto actions')
        return {'actions': actions}

    async def handler(ws):
        await ws.send(codec.packb(dict(model_family='moto', action_dim=7,
            action_contract='calvin', checkpoint=str(Path(args.checkpoint).resolve()))))
        async for payload in ws:
            try:
                reply = await asyncio.get_running_loop().run_in_executor(executor, infer, codec.unpackb(payload))
                await ws.send(codec.packb(reply))
            except Exception as exc:
                await ws.send(f'{type(exc).__name__}: {exc}')

    def health(connection, request):
        if request.path == '/healthz':
            return connection.respond(http.HTTPStatus.OK, 'OK\n')

    async def run():
        async with serve(handler, '127.0.0.1', args.port, compression=None,
                         max_size=None, process_request=health):
            await asyncio.Future()
    try:
        asyncio.run(run())
    finally:
        executor.shutdown()


if __name__ == '__main__':
    main()
