"""Run remaining individual models + evaluation sequentially inside Colab."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


WORK_DIR = Path("/content/work")
RUNS_ROOT = WORK_DIR / "runs" / "individual_total_2745"
DONE_PATH = WORK_DIR / "QUEUE_DONE.json"
BUNDLE_ZIP = WORK_DIR / "runs_individual_total_2745.zip"
MODELS = ("tcn", "multiscale_tcn", "bilstm", "transformer")


def main() -> None:
    try:
        for model_name in MODELS:
            timing_path = RUNS_ROOT / model_name / "timing.json"
            if timing_path.is_file():
                print(f"[queue] Skipping {model_name}; timing.json already exists.", flush=True)
                continue
            print(f"[queue] Starting {model_name} at {datetime.now(timezone.utc).isoformat()}", flush=True)
            env = dict(os.environ)
            env["MODEL_NAME"] = model_name
            env["PYTHONUNBUFFERED"] = "1"
            subprocess.check_call([sys.executable, "-u", "/content/work/colab_train_one.py"], env=env)

        print(f"[queue] Starting colab_eval_suite.py at {datetime.now(timezone.utc).isoformat()}", flush=True)
        subprocess.check_call([sys.executable, "-u", "/content/work/colab_eval_suite.py"])

        DONE_PATH.write_text(
            json.dumps(
                {
                    "ok": True,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "zip_bytes": BUNDLE_ZIP.stat().st_size if BUNDLE_ZIP.is_file() else 0,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("[queue] ALL DONE.", flush=True)
    except Exception:
        DONE_PATH.write_text(
            json.dumps(
                {
                    "ok": False,
                    "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "error": traceback.format_exc(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
