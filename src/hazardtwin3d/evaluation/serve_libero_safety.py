"""Local-only OpenPI server for the released LIBERO-Safety pi0.5 checkpoint."""
import argparse
from pathlib import Path
import logging
import sys

# Direct file execution puts evaluation/ first on sys.path, where openpi.py
# would shadow the installed openpi package. Keep the project root instead.
if __package__ in (None, ""):
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path
                   if Path(entry or ".").resolve() != script_dir]
    sys.path.insert(0, str(script_dir.parent))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--port', type=int, default=8001)
    p.add_argument('--check-imports', action='store_true', help='Check this exact entrypoint without loading weights')
    args = p.parse_args()
    from openpi.policies import policy_config
    from openpi.training import config
    from openpi.shared import normalize
    from openpi.serving import websocket_policy_server
    if args.check_imports:
        print('LIBERO-Safety server imports OK; no weights loaded.', flush=True)
        return
    checkpoint = args.checkpoint.expanduser().resolve()
    stats = checkpoint / 'assets/lerobot'
    if not (checkpoint / 'params/_METADATA').is_file():
        raise FileNotFoundError(f'Missing params/_METADATA in {checkpoint}')
    policy = policy_config.create_trained_policy(config.get_config('pi05_libero'), checkpoint,
                                               norm_stats=normalize.load(stats))
    metadata = {**policy.metadata, 'model': 'pi05_libero_safety', 'checkpoint': str(checkpoint)}
    websocket_policy_server.WebsocketPolicyServer(policy, host='127.0.0.1', port=args.port,
                                                   metadata=metadata).serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, force=True)
    main()
