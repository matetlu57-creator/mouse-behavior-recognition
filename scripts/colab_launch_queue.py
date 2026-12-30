"""Launch colab_train_queue.py detached so colab_run_script returns in <5s."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time


WORK_DIR = Path("/content/work")
LOG_PATH = WORK_DIR / "queue.log"


def main() -> None:
    log_handle = LOG_PATH.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-u", "/content/work/colab_train_queue.py"],
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    time.sleep(3.0)
    rc = proc.poll()
    print(f"Launched colab_train_queue.py pid={proc.pid} poll={rc} log={LOG_PATH}", flush=True)
    if rc is not None:
        raise RuntimeError(f"Queue exited immediately with rc={rc}:\n{LOG_PATH.read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
