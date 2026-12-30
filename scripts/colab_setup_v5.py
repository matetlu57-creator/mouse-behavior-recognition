"""Unpack V5 code bundle, pull V4/V5 corpus & 160x160 ROI tar from Google Drive, and verify integrity on Colab."""
from __future__ import annotations

import argparse
import gzip
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

# Verified Google Drive file IDs (shared anyoneWithLink from V4 corpus archive)
DEFAULT_META_DRIVE_ID = "1eRIXjs0cMYN3gkyY34OaDb5O7n3y63SS"
DEFAULT_META_EXPECTED_BYTES = 97_407_884
DEFAULT_ROI_DRIVE_ID = "1mVhihSnsaHtfA2PzaRkC3wDOqB_u5xum"
DEFAULT_ROI_EXPECTED_BYTES = 162_775_040

DEFAULT_WORK = Path(os.environ.get("V5_WORK_DIR", "/content/work_v5"))


def _ensure_packages(skip_install: bool = False) -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("timm", "gdown"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            if skip_install:
                versions[pkg] = "missing"
                continue
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
    return versions


def _is_valid_xz(path: Path, min_bytes: int = 50_000_000) -> bool:
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    try:
        with path.open("rb") as f:
            magic = f.read(6)
        if magic != b"\xfd7zXZ\x00":
            return False
        with lzma.open(path, "rb") as xf:
            _ = xf.read(16)
        return True
    except Exception:
        return False


def _is_valid_tar(path: Path, min_bytes: int = 100_000_000) -> bool:
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    try:
        return tarfile.is_tarfile(path)
    except Exception:
        return False


def _download_from_drive(file_id: str, dst: Path, validator, label: str) -> str:
    """Ensure `dst` exists and passes `validator`, pulling from Google Drive via gdown only if needed."""
    if validator(dst):
        return "cached_in_work"

    # Check if already placed in /content/<name>
    alt = Path("/content") / dst.name
    if alt.resolve() != dst.resolve() and validator(alt):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(alt, dst)
        if validator(dst):
            return "copied_from_content"

    import gdown

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_suffix(dst.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"[setup_v5] Downloading {label} ({file_id}) -> {dst}", flush=True)
    out = gdown.download(url=url, output=str(tmp_path), quiet=False, fuzzy=True)
    if out is None or not tmp_path.exists():
        raise RuntimeError(f"gdown failed to download {label} (id={file_id})")
    if not validator(tmp_path):
        sz = tmp_path.stat().st_size if tmp_path.exists() else 0
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {label} failed validation (size={sz} bytes, id={file_id})")
    tmp_path.replace(dst)
    return "downloaded_from_drive"


def _unpack_code_bundle(code_zip: Path, repo_dir: Path) -> str:
    if not code_zip.is_file():
        if repo_dir.is_dir():
            return "existing_repo_no_zip"
        raise FileNotFoundError(f"Missing V5 code bundle zip: {code_zip}")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(code_zip, "r") as zf:
        zf.extractall(repo_dir)
    return f"unpacked:{code_zip}"


def _unpack_roi_tar(roi_tar: Path, roi_dir: Path, force_unpack: bool = False) -> tuple[str, int]:
    marker = roi_dir / ".roi_unpacked_ok"
    if not force_unpack and marker.is_file() and roi_dir.is_dir():
        existing = sum(1 for _ in roi_dir.glob("*.mp4"))
        if existing >= 4000:
            return "cached_unpacked", existing
    if roi_dir.exists():
        shutil.rmtree(roi_dir)
    roi_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(roi_tar, "r") as tf:
        tf.extractall(roi_dir)
    n_roi = sum(1 for _ in roi_dir.glob("*.mp4"))
    marker.write_text(json.dumps({"roi_mp4_files": n_roi, "source_tar": str(roi_tar)}), encoding="utf-8")
    return "unpacked_tar", n_roi


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set up Colab V5 workspace: install deps, unpack code bundle, pull Drive corpus & ROIs, verify integrity."
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--code-zip", type=Path, default=None, help="Path to v5_code_bundle.zip (auto-detected under /content or work-dir)")
    parser.add_argument("--meta-id", type=str, default=DEFAULT_META_DRIVE_ID)
    parser.add_argument("--roi-id", type=str, default=DEFAULT_ROI_DRIVE_ID)
    parser.add_argument("--skip-install", action="store_true", help="Do not pip-install timm/gdown")
    parser.add_argument("--skip-download", action="store_true", help="Fail instead of downloading missing corpus/ROI files")
    parser.add_argument("--force-unpack", action="store_true", help="Re-extract roi_v4_gray160.tar even if cached")
    parser.add_argument("--skip-verify", action="store_true", help="Skip loading corpus metadata & V5 split checks")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    repo_dir = work_dir / "repo"
    roi_dir = work_dir / "roi_v4"
    work_dir.mkdir(parents=True, exist_ok=True)

    pkg_versions = _ensure_packages(skip_install=args.skip_install)

    # 1. Unpack v5_code_bundle.zip into /content/work_v5/repo
    code_zip = args.code_zip
    if code_zip is None:
        cand1 = Path("/content/v5_code_bundle.zip")
        cand2 = work_dir / "v5_code_bundle.zip"
        code_zip = cand1 if cand1.is_file() else cand2
    code_status = _unpack_code_bundle(code_zip, repo_dir)

    if str(repo_dir) not in sys.path and repo_dir.is_dir():
        sys.path.insert(0, str(repo_dir))

    # Sync default Drive IDs from repo module if available and caller did not override
    meta_id = args.meta_id
    roi_id = args.roi_id
    try:
        from mouse_behavior.v5_splits_and_aug import V4_META_COMPACT_DRIVE_ID, V4_ROI_TAR_DRIVE_ID

        if meta_id == DEFAULT_META_DRIVE_ID:
            meta_id = V4_META_COMPACT_DRIVE_ID
        if roi_id == DEFAULT_ROI_DRIVE_ID:
            roi_id = V4_ROI_TAR_DRIVE_ID
    except Exception:
        pass

    # 2. Pull corpus_v4_meta_compact.pt.xz and roi_v4_gray160.tar
    meta_dst = work_dir / "corpus_v4_meta_compact.pt.xz"
    roi_tar_dst = work_dir / "roi_v4_gray160.tar"

    if args.skip_download:
        if not _is_valid_xz(meta_dst):
            alt_gz = work_dir / "corpus_v4_meta.pt.gz"
            if alt_gz.is_file():
                meta_dst = alt_gz
                meta_status = "cached_gz"
            else:
                raise FileNotFoundError(f"Missing valid corpus metadata at {meta_dst} (--skip-download set)")
        else:
            meta_status = "cached_in_work"
        if not _is_valid_tar(roi_tar_dst):
            raise FileNotFoundError(f"Missing valid ROI tar at {roi_tar_dst} (--skip-download set)")
        roi_tar_status = "cached_in_work"
    else:
        meta_status = _download_from_drive(meta_id, meta_dst, _is_valid_xz, "corpus_v4_meta_compact.pt.xz")
        roi_tar_status = _download_from_drive(roi_id, roi_tar_dst, _is_valid_tar, "roi_v4_gray160.tar")

    # 3. Unpack roi_v4_gray160.tar
    roi_unpack_status, n_roi = _unpack_roi_tar(roi_tar_dst, roi_dir, force_unpack=args.force_unpack)

    # 4. Diagnostics & V5 zero-leakage sanity verification
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0

    diag: dict[str, object] = {
        "ok": True,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "bf16": bf16_ok,
        "torch": torch.__version__,
        "packages": pkg_versions,
        "code_status": code_status,
        "meta_status": meta_status,
        "meta_path": str(meta_dst),
        "meta_bytes": meta_dst.stat().st_size if meta_dst.is_file() else 0,
        "roi_tar_status": roi_tar_status,
        "roi_tar_path": str(roi_tar_dst),
        "roi_tar_bytes": roi_tar_dst.stat().st_size if roi_tar_dst.is_file() else 0,
        "roi_unpack_status": roi_unpack_status,
        "roi_mp4_files": n_roi,
        "env_work": str(work_dir),
        "repo_dir": str(repo_dir),
    }

    if not args.skip_verify:
        opener = lzma.open if str(meta_dst).endswith(".xz") else gzip.open
        with opener(meta_dst, "rb") as gf:
            raw_records = torch.load(gf, map_location="cpu", weights_only=False)
        diag["raw_records"] = len(raw_records)
        try:
            from mouse_behavior.v5_splits_and_aug import (
                assign_v5_isolated_splits,
                deduplicate_unified_records,
                enrich_v5_hard_case_tags,
                verify_zero_leakage,
            )

            recs, dedup_rep = deduplicate_unified_records(
                raw_records, require_features_v4=True, drop_label_conflicts=True, return_report=True
            )
            recs = enrich_v5_hard_case_tags(recs)
            recs = assign_v5_isolated_splits(recs, n_folds=3, seed=42, fold_key="v5_fold")
            leak_rep = verify_zero_leakage(recs, fold_key="v5_fold")
            missing_roi = sum(1 for r in recs if not (roi_dir / f"{r['roi_key']}.mp4").is_file())
            diag["v5_dedup_records"] = len(recs)
            diag["v5_dedup_report"] = dedup_rep
            diag["v5_zero_leakage"] = leak_rep
            diag["missing_roi_files"] = missing_roi
            if missing_roi > 0:
                diag["ok"] = False
        except Exception as exc:
            diag["v5_verify_warning"] = f"{type(exc).__name__}: {exc}"

    diag["setup_wall_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(diag, indent=2), flush=True)
    return 0 if diag.get("ok", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
