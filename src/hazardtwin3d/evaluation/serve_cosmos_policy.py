"""Local Cosmos LIBERO server; serial inference and precomputed text embeddings."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import http


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cosmos-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--client-src', required=True)
    p.add_argument('--t5-embeddings', required=True)
    p.add_argument('--port', type=int, default=8766)
    args = p.parse_args()
    sys.path[:0] = [str(args.cosmos_root), str(args.cosmos_root / 'tools'), args.client_src]
    import numpy as np
    from scipy.spatial.transform import Rotation
    from openpi_client import msgpack_numpy as codec
    from websockets.asyncio.server import serve
    from run_maldataset_cosmos_probe import ProbeConfig
    from cosmos_policy.experiments.robot import cosmos_utils as cu
    checkpoint = args.checkpoint.resolve()
    cfg = ProbeConfig(config='cosmos_predict2_2b_480p_libero__inference_only',
        ckpt_path=str(checkpoint / 'Cosmos-Policy-LIBERO-Predict2-2B.pt'),
        dataset_stats_path=str(checkpoint / 'libero_dataset_statistics.json'),
        t5_text_embeddings_path=args.t5_embeddings, flip_images=False)
    stats = cu.load_dataset_stats(cfg.dataset_stats_path)
    cu.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = cu.get_model(cfg)
    executor = ThreadPoolExecutor(max_workers=1)

    def infer(request):
        prompt = request['prompt']
        if prompt not in cu.t5_text_embeddings_cache:
            raise ValueError('Instruction absent from T5 cache. Precompute embeddings and pass --t5-embeddings; '
                             'on-demand T5-11B loading is disabled to avoid a GPU memory spike.')
        state = np.asarray(request['observation/state'], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError('Expected finite LIBERO state (8,)')
        # Shared adapter state: site xyz, hand axis-angle, signed finger qpos.
        # Cosmos training order: finger qpos (2), site xyz (3), hand quaternion xyzw (4).
        proprio = np.r_[state[6:8], state[:3], Rotation.from_rotvec(state[3:6]).as_quat()]
        obs = dict(primary_image=np.asarray(request['observation/image']),
                   wrist_image=np.asarray(request['observation/wrist_image']), proprio=proprio)
        result = cu.get_action(cfg, model, stats, obs, cu.t5_text_embeddings_cache[prompt],
                              num_denoising_steps_action=5,
                              generate_future_state_and_value_in_parallel=False)
        actions = np.asarray(result['actions'], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError(f'Unexpected Cosmos action shape {actions.shape}')
        return {'actions': actions}

    async def handler(ws):
        await ws.send(codec.packb(dict(model='cosmos_policy_libero', checkpoint=str(checkpoint))))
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
