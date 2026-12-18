"""Serialize only X5 startup on each node. Give control back to the simulator at its first frame."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def launch(command, lock_path, timeout=300, attempts=3):
    ready = Path("scene-ready")
    if ready.exists() or not command or timeout <= 0 or attempts < 1:
        raise ValueError("Expected a fresh episode directory and a bounded launch")
    for attempt in range(attempts):
        with open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            child = subprocess.Popen(command, start_new_session=True)
            deadline = time.monotonic() + timeout
            try:
                while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                    time.sleep(.25)
                if not ready.exists() and child.poll() is None:
                    print("X5 startup deadline reached", attempt + 1, flush=True, file=sys.stderr)
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        if ready.exists():
            # Never replay or interrupt an episode once observations may have reached the policy.
            return child.wait()
        print("X5 reset exited before first observation", child.returncode, flush=True, file=sys.stderr)
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", required=True)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    sys.exit(launch(args.command, args.lock, args.timeout))
