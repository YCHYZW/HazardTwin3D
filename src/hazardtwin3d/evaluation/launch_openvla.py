"""Launch OpenVLA with the common three-worker evaluation scheduler."""
import signal
from hazardtwin3d.evaluation.launch_openpi import main

if __name__ == '__main__':
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main(policy_kind='openvla'))
