"""Reuse the OpenPI launcher with the LIBERO-Safety model/action contract."""
import signal
from hazardtwin3d.evaluation.launch_openpi import main

if __name__ == '__main__':
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main(policy_kind='libero_safety'))
