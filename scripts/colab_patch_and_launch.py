"""Write updated colab_train_one.py on Colab, clean incomplete runs, and launch detached queue."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import time


WORK_DIR = Path("/content/work")
RUNS_ROOT = WORK_DIR / "runs" / "individual_total_2745"
LOG_PATH = WORK_DIR / "queue.log"
DONE_PATH = WORK_DIR / "QUEUE_DONE.json"

TRAIN_ONE_SRC = r'''"""Train one individual model on Colab GPU using the pre-cached 80/20 dataset."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time

import torch


WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
CACHE_PATH = WORK_DIR / "dataset_cache_80_20.pt"
MANIFEST_PATH = WORK_DIR / "dataset" / "manifest_80_20.json"
RUNS_ROOT = WORK_DIR / "runs" / "individual_total_2745"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_name = os.environ["MODEL_NAME"].strip()
    sys.path.insert(0, str(REPO_DIR))

    import mouse_behavior.engine as engine

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    cache = torch.load(CACHE_PATH, weights_only=False)
    for split in ("train", "val"):
        for sample in cache[f"{split}_samples"]:
            if "xy" not in sample:
                n, t = sample["features"].shape[:2]
                sample["xy"] = torch.zeros((n, t, 7, 2), dtype=torch.float32)
                sample["confidence"] = torch.zeros((n, t, 7), dtype=torch.float32)
                sample["point_mask"] = torch.zeros((n, t, 7), dtype=torch.bool)
    print(f"[{model_name}] Loaded dataset cache in {time.perf_counter() - t_load:.2f}s", flush=True)

    class CachedClipDataset(torch.utils.data.Dataset):
        def __init__(self, manifest: str | Path, split: str, data_config: dict | None = None):
            self.base = Path(manifest).expanduser().resolve().parent
            self.split = split
            self.entries = cache[f"{split}_entries"]
            self.samples = cache[f"{split}_samples"]
            self.config = dict(data_config or {})

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int) -> dict:
            return self.samples[index]

    def cached_provenance(dataset) -> dict:
        return cache[f"{dataset.split}_provenance"]

    engine.ClipDataset = CachedClipDataset
    engine.dataset_provenance = cached_provenance

    config_path = REPO_DIR / "configs" / "experiments_total_2745" / f"{model_name}.json"
    out_dir = RUNS_ROOT / model_name
    if (out_dir / "timing.json").exists():
        print(f"[{model_name}] Existing timing.json found; skipping training.", flush=True)
        return 0
    if out_dir.exists():
        print(f"[{model_name}] Cleaning incomplete run directory {out_dir}", flush=True)
        shutil.rmtree(out_dir)

    t0 = time.perf_counter()
    train_res = engine.train(config_path, MANIFEST_PATH, out_dir, device_name="cuda")
    train_wall_s = time.perf_counter() - t0

    peak_train_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_eval = time.perf_counter()
    eval_val = engine.evaluate(out_dir / "best.pt", MANIFEST_PATH, split="val", device_name="cuda")
    eval_wall_s = time.perf_counter() - t_eval
    peak_eval_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    (out_dir / "eval_val.json").write_text(
        json.dumps(eval_val, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    timing = {
        "model": model_name,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_result": train_res,
        "train_wall_seconds": round(train_wall_s, 3) if train_wall_s is not None else None,
        "eval_val_wall_seconds": round(eval_wall_s, 3),
        "peak_train_vram_mb": round(peak_train_mb, 3),
        "peak_eval_vram_mb": round(peak_eval_mb, 3),
        "val_loss": eval_val["loss"],
        "val_macro_f1": eval_val["frame_metrics"]["macro_f1_known_classes"],
    }
    (out_dir / "timing.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[{model_name}] DONE: {json.dumps(timing, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    main()
'''


def main() -> None:
    assert (WORK_DIR / "colab_eval_suite.py").is_file(), "Missing colab_eval_suite.py"
    assert (WORK_DIR / "colab_train_queue.py").is_file(), "Missing colab_train_queue.py"
    assert (WORK_DIR / "dataset_cache_80_20.pt").is_file(), "Missing dataset_cache_80_20.pt"

    (WORK_DIR / "colab_train_one.py").write_text(TRAIN_ONE_SRC, encoding="utf-8")
    DONE_PATH.unlink(missing_ok=True)
    for model_name in ("tcn", "multiscale_tcn", "bilstm", "transformer"):
        mdir = RUNS_ROOT / model_name
        if mdir.exists() and not (mdir / "timing.json").is_file():
            print(f"Removing incomplete directory: {mdir}", flush=True)
            shutil.rmtree(mdir)

    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv"], check=False)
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
