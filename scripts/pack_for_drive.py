"""Pack F:\\总数据集 (full 5.49 GB incl. clip.mp4) and Colab code bundle for Google Drive."""
from __future__ import annotations

import json
from pathlib import Path
import time
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOTAL_ROOT = Path(r"F:\总数据集")
STAGING_DIR = PROJECT_ROOT / "staging"
DATASET_ZIP = STAGING_DIR / "mouse_behavior_total_dataset_2745_full.zip"
CODE_ZIP = STAGING_DIR / "mouse_behavior_code_bundle.zip"


def build_dataset_zip() -> dict:
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    files = sorted(p for p in TOTAL_ROOT.rglob("*") if p.is_file())
    counts = {"mp4": 0, "tracks": 0, "meta": 0, "ann": 0, "other": 0}
    raw_bytes = 0

    with zipfile.ZipFile(DATASET_ZIP, "w", allowZip64=True) as zf:
        for idx, fp in enumerate(files, 1):
            rel = fp.relative_to(TOTAL_ROOT).as_posix()
            raw_bytes += fp.stat().st_size
            if fp.suffix.lower() == ".mp4":
                zf.write(fp, arcname=rel, compress_type=zipfile.ZIP_STORED)
                counts["mp4"] += 1
            else:
                zf.write(fp, arcname=rel, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
                if fp.name == "tracks.json":
                    counts["tracks"] += 1
                elif fp.name == "metadata.json":
                    counts["meta"] += 1
                elif fp.name == "annotation.json":
                    counts["ann"] += 1
                else:
                    counts["other"] += 1
            if idx % 2000 == 0:
                print(f"  packed {idx}/{len(files)} files ({time.perf_counter() - t0:.1f}s)...", flush=True)

    with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
        n_entries = len(zf.infolist())
    assert counts["mp4"] == 2745 and counts["tracks"] == 2745 and counts["meta"] == 2745 and counts["ann"] == 2745, counts
    return {
        "path": str(DATASET_ZIP),
        "entries": n_entries,
        "raw_bytes": raw_bytes,
        "zip_bytes": DATASET_ZIP.stat().st_size,
        "counts": counts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_code_zip() -> dict:
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    include_files: list[Path] = [
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "manifests" / "individual_total_2745_colab.json",
        PROJECT_ROOT / "scripts" / "colab_setup.py",
        PROJECT_ROOT / "scripts" / "colab_train_one.py",
        PROJECT_ROOT / "scripts" / "colab_eval_suite.py",
    ]
    include_files.extend(sorted((PROJECT_ROOT / "mouse_behavior").rglob("*.py")))
    include_files.extend(sorted((PROJECT_ROOT / "configs" / "experiments_total_2745").glob("*.json")))

    with zipfile.ZipFile(CODE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in include_files:
            rel = fp.relative_to(PROJECT_ROOT).as_posix()
            zf.write(fp, arcname=rel)

    return {
        "path": str(CODE_ZIP),
        "entries": len(include_files),
        "zip_bytes": CODE_ZIP.stat().st_size,
    }


def main() -> int:
    code_info = build_code_zip()
    print("CODE_BUNDLE:", json.dumps(code_info, ensure_ascii=False))
    ds_info = build_dataset_zip()
    print("DATASET_FULL:", json.dumps(ds_info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
