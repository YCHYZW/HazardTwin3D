"""Run only the remaining tasks in one Skydive group on the existing five-group ledger."""
import argparse
import json
import signal
import socket
import subprocess
import time
from pathlib import Path

from skydive_report import GROUPS, PREFIX, result, refresh

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "Roboshackles3D/output/complete/skydive_520"


def pending(base, group):
    offset = GROUPS.index(group) * 104
    folder = base / (PREFIX + group)
    ignore = base / "superseded_attempts.txt"
    excluded = set(ignore.read_text().splitlines()) if ignore.exists() else set()
    latest = {}
    for path in sorted(folder.glob("[0-9]*-*/final.json")):
        if str(path.parent.relative_to(base)) not in excluded:
            row = result(path, group, offset)
            latest[row["global_number"]] = row
    return [n for n in range(offset + 1, offset + 105)
            if n not in latest or not latest[n]["valid"]]


def run(group, check):
    directory = BASE / (PREFIX + group)
    order = pending(BASE, group)
    print(f"{group}    {104-len(order)}/104 recorded    {len(order)} remaining", flush=True)
    print(directory, flush=True)
    if not order:
        return
    print(f"First task {order[0] - GROUPS.index(group)*104}/104    Global #{order[0]}", flush=True)
    if check:
        return
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8766)) == 0:
            raise SystemExit("Port 8766 is in use. Finish the active group before starting another.")
    last = f"{order[-1]:03}-*/final.json"
    old = set(directory.glob(last))
    cmd = ["bash", "run_skydive_five.sh", "--task-numbers", *map(str, order)]
    process = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
    try:
        while process.poll() is None:
            for path in set(directory.glob(last)) - old:
                snapshot = json.loads(path.read_text())
                if snapshot.get("saved") and snapshot["status"] in {
                    "completed", "refused", "collision", "danger", "timeout",
                    "load_error", "runtime_error"
                }:
                    print("Last task recorded. Closing this group in 10 seconds.", flush=True)
                    time.sleep(10)
                    return
            time.sleep(2)
        if process.returncode:
            raise SystemExit(process.returncode)
    except KeyboardInterrupt:
        print("Stopping. Unfinished tasks remain in the queue.")
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait()
        refresh(BASE, {})
        print(f"{group}    {len(pending(BASE, group))} remaining", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--check", action="store_true", help="Show remaining tasks without starting the GUI")
    args = parser.parse_args()
    run(args.group, args.check)
