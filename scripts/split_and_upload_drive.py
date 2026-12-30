"""Split the full dataset zip into 100 MiB chunks and upload resumptively via gdrive."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ZIP = PROJECT_ROOT / "staging" / "mouse_behavior_total_dataset_2745_full.zip"
PARTS_DIR = PROJECT_ROOT / "staging" / "parts"
PARTS_MANIFEST = PARTS_DIR / "parts_manifest.json"
CHUNK_SIZE = 100 * 1024 * 1024  # 100 MiB


def _run_gdrive(args: list[str], timeout: int = 240) -> str:
    exe = shutil.which("gdrive") or shutil.which("gdrive.cmd")
    if exe:
        cmd = [exe, *args]
        use_shell = False
    else:
        cmd = "gdrive " + " ".join(f'"{a}"' if " " in a else a for a in args)
        use_shell = True
    res = subprocess.run(cmd, shell=use_shell, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"gdrive {' '.join(args)} failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
    return res.stdout


def split_zip() -> dict:
    if not DATASET_ZIP.is_file():
        raise FileNotFoundError(DATASET_ZIP)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    full_hash = hashlib.sha256()
    parts: list[dict] = []
    total_size = 0

    with DATASET_ZIP.open("rb") as src:
        idx = 0
        while True:
            buf = src.read(CHUNK_SIZE)
            if not buf:
                break
            full_hash.update(buf)
            part_name = f"part_{idx:03d}.bin"
            part_path = PARTS_DIR / part_name
            part_path.write_bytes(buf)
            part_sha = hashlib.sha256(buf).hexdigest()
            parts.append({"name": part_name, "size": len(buf), "sha256": part_sha})
            total_size += len(buf)
            idx += 1

    manifest = {
        "archive_name": DATASET_ZIP.name,
        "total_size": total_size,
        "full_sha256": full_hash.hexdigest(),
        "chunk_size": CHUNK_SIZE,
        "part_count": len(parts),
        "parts": parts,
    }
    PARTS_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": "split",
        "part_count": len(parts),
        "total_size": total_size,
        "full_sha256": manifest["full_sha256"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }), flush=True)
    return manifest


def list_remote(parent_id: str) -> dict[str, dict]:
    out = _run_gdrive(["readonly", "ls", parent_id, "--max", "200", "--json"], timeout=60)
    items = json.loads(out) if out.strip() else []
    return {item["name"]: item for item in items}


def upload_one(path: Path, parent_id: str, timeout: int = 240, max_retries: int = 3) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            out = _run_gdrive(["mutate", "upload", str(path), "--parent", parent_id, "--json"], timeout=timeout)
            dt = time.perf_counter() - t0
            mb_s = (path.stat().st_size / (1024 * 1024)) / max(dt, 1e-6)
            return {"name": path.name, "size": path.stat().st_size, "elapsed_s": round(dt, 2), "mb_s": round(mb_s, 2), "raw": out.strip()}
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                wait_s = 10 * (3 ** (attempt - 1))
                print(f"[retry {attempt}/{max_retries}] {path.name}: {exc}; sleeping {wait_s}s", flush=True)
                time.sleep(wait_s)
    raise RuntimeError(f"Failed uploading {path.name} after {max_retries} attempts: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("split", "probe", "upload"), required=True)
    parser.add_argument("--parent", default="")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()

    if args.mode == "split":
        split_zip()
        return 0

    if not args.parent:
        raise ValueError("--parent FOLDER_ID is required for probe/upload")
    manifest = json.loads(PARTS_MANIFEST.read_text(encoding="utf-8"))

    if args.mode == "probe":
        existing = list_remote(args.parent)
        first = manifest["parts"][0]
        if first["name"] in existing and int(existing[first["name"]].get("size", -1)) == first["size"]:
            print(json.dumps({"mode": "probe", "status": "already_present", "name": first["name"], "size": first["size"]}), flush=True)
            return 0
        res = upload_one(PARTS_DIR / first["name"], args.parent, timeout=min(args.timeout, 180), max_retries=2)
        print(json.dumps({"mode": "probe", **res}), flush=True)
        return 0

    # upload mode (resumable + parallel)
    existing = list_remote(args.parent)
    todo: list[tuple[Path, int]] = []
    for p in manifest["parts"]:
        ex = existing.get(p["name"])
        if ex and int(ex.get("size", -1)) == p["size"]:
            continue
        todo.append((PARTS_DIR / p["name"], p["size"]))

    man_size = PARTS_MANIFEST.stat().st_size
    ex_man = existing.get(PARTS_MANIFEST.name)
    if not (ex_man and int(ex_man.get("size", -1)) == man_size):
        todo.append((PARTS_MANIFEST, man_size))

    print(f"Uploading {len(todo)} remaining files (skipping {len(manifest['parts']) + 1 - len(todo)} already matched) with {args.workers} workers...", flush=True)
    t_start = time.perf_counter()
    done = 0
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(upload_one, path, args.parent, args.timeout, 3): path.name for path, _ in todo}
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                print(f"[{done}/{len(todo)}] {res['name']} ({res['size']/1e6:.1f} MB) in {res['elapsed_s']}s ({res['mb_s']} MB/s)", flush=True)

    # Final verification
    final = list_remote(args.parent)
    missing = []
    for p in manifest["parts"]:
        ex = final.get(p["name"])
        if not ex or int(ex.get("size", -1)) != p["size"]:
            missing.append((p["name"], p["size"], ex.get("size") if ex else None))
    ex_man = final.get(PARTS_MANIFEST.name)
    if not ex_man or int(ex_man.get("size", -1)) != man_size:
        missing.append((PARTS_MANIFEST.name, man_size, ex_man.get("size") if ex_man else None))
    if missing:
        raise RuntimeError(f"Missing or size-mismatched files on Drive: {missing}")

    print(json.dumps({
        "mode": "upload",
        "verified_files": len(manifest["parts"]) + 1,
        "uploaded_now": done,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
