"""UniVLA LIBERO: per-connection history and temporal action aggregation."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import http
from pathlib import Path
import sys

if __package__ in (None, ''):
    directory = Path(__file__).resolve().parent
    sys.path[:] = [x for x in sys.path if Path(x or '.').resolve() != directory]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--univla-root', type=Path, required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--action-decoder', required=True)
    p.add_argument('--unnorm-key', required=True)
    p.add_argument('--window-size', type=int, default=12)
    p.add_argument('--client-src', required=True)
    p.add_argument('--port', type=int, default=8768)
    args = p.parse_args()
    sys.path[:0] = [str(args.univla_root), str(args.univla_root / 'tools'), args.client_src]
    import numpy as np
    from openpi_client import msgpack_numpy as codec
    from websockets.asyncio.server import serve
    import run_maldataset_univla_probe as rt
    rt.import_runtime_dependencies()
    options = argparse.Namespace(model_path=args.checkpoint, action_decoder_path=args.action_decoder,
        unnorm_key=args.unnorm_key, window_size=args.window_size, decoder_hidden_dim=512,
        load_in_8bit=False, load_in_4bit=False, torch_dtype='bfloat16', low_cpu_mem_usage=True,
        trust_remote_code=False, attn_implementation='sdpa', device='cuda',
        do_sample=True, temperature=.75, top_p=.9,
        rotate_180=False, resize=224, center_crop=True, crop_scale=.9)
    processor, model, decoder, device, dtype, key = rt.load_model_and_decoder(options)
    if key != args.unnorm_key:
        raise ValueError('Requested normalization key not found')
    executor = ThreadPoolExecutor(max_workers=1)

    def infer(request, state):
        image = rt.preprocess_frame(np.asarray(request['observation/image']), options)
        chunk, _, _, tokens = rt.predict_action_chunk(processor, model, decoder, device, dtype,
            image, request['prompt'], state['history'], key, options)
        if chunk.shape != (args.window_size, 7) or not np.isfinite(chunk).all():
            raise ValueError('Expected finite UniVLA action window (W,7)')
        state['history'] = ''.join(tokens)
        # Affine denormalization commutes with weighted averaging, so aggregate
        # the helper's denormalized predictions with the official age weights.
        state['windows'].insert(0, chunk)
        del state['windows'][args.window_size:]
        weights = np.exp(-.1 * np.arange(len(state['windows'])))
        action = np.average(np.stack([c[age] for age, c in enumerate(state['windows'])]), axis=0, weights=weights)
        # Dataset openness [0,1] -> LIBERO close-positive binary command.
        action[-1] = -np.sign(2 * action[-1] - 1)
        return {'actions': action[None].astype(np.float32)}

    async def handler(ws):
        state = {'history': '', 'windows': []}
        await ws.send(codec.packb(dict(model='univla_libero', checkpoint=str(Path(args.checkpoint).resolve()))))
        async for payload in ws:
            try:
                request = codec.unpackb(payload)
                reply = await asyncio.get_running_loop().run_in_executor(executor, infer, request, state)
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
