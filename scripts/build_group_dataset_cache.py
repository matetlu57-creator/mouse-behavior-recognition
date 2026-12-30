"""Build deterministic train (F:\\人工数据集) and val (F:\\启发式数据集) 10 Hz caches."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_data import build_dataset_samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 10 Hz subgroup dataset caches.")
    parser.add_argument("--train-root", default=r"F:\人工数据集")
    parser.add_argument("--val-root", default=r"F:\启发式数据集")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "group_v1" / "cache"))
    parser.add_argument("--train-neg", type=int, default=260)
    parser.add_argument("--val-neg", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples, train_audit = build_dataset_samples(
        args.train_root,
        dataset_tag="manual_train",
        max_huddle_windows_per_clip=4,
        max_negatives_target=args.train_neg,
        seed=args.seed,
    )
    val_samples, val_audit = build_dataset_samples(
        args.val_root,
        dataset_tag="heuristic_val",
        max_huddle_windows_per_clip=1,
        max_negatives_target=args.val_neg,
        seed=args.seed + 1,
    )

    overlap_sessions = sorted(set(train_audit["sessions"]) & set(val_audit["sessions"]))
    # Note: non-target negative source folders in val might share session names? Check positive target sessions strictly too!
    pos_train_sessions = {s["session_id"] for s in train_samples if s["is_positive"]}
    pos_val_sessions = {s["session_id"] for s in val_samples if s["is_positive"]}
    pos_overlap = sorted(pos_train_sessions & pos_val_sessions)

    with (out_dir / "train_samples.pkl").open("wb") as f:
        pickle.dump(train_samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "val_samples.pkl").open("wb") as f:
        pickle.dump(val_samples, f, protocol=pickle.HIGHEST_PROTOCOL)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "overlap_all_sessions": overlap_sessions,
        "overlap_positive_sessions": pos_overlap,
        "train_total_samples": len(train_samples),
        "val_total_samples": len(val_samples),
        "train_audit": train_audit,
        "val_audit": val_audit,
    }
    (out_dir / "cache_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== GROUP DATASET CACHE BUILT ===")
    print(f"Train samples: {len(train_samples)} | pos_clips={train_audit['positive_clips']} | pos_samples={train_audit['positive_samples']}")
    print(f"Train negatives={sum(train_audit['negative_samples'].values())} | torso_px={train_audit['torso_px_summary']}")
    print(f"Val   samples: {len(val_samples)} | pos_clips={val_audit['positive_clips']} | pos_samples={val_audit['positive_samples']}")
    print(f"Val   negatives={sum(val_audit['negative_samples'].values())} | torso_px={val_audit['torso_px_summary']}")
    print(f"Positive session overlap: {len(pos_overlap)} {pos_overlap} | All session overlap: {len(overlap_sessions)} {overlap_sessions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
