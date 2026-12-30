"""Build Train-only hard-negative-augmented v2 cache and Train physics stats (zero Val leakage)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_data import (
    build_dataset_samples,
    compute_train_physics_stats,
    mine_train_hard_negatives,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build v2 10 Hz subgroup dataset caches and Train physics stats.")
    parser.add_argument("--train-root", default=r"F:\人工数据集")
    parser.add_argument("--val-root", default=r"F:\启发式数据集")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "group_v2" / "cache"))
    parser.add_argument("--train-neg", type=int, default=160)
    parser.add_argument("--val-neg", type=int, default=350)
    parser.add_argument("--hard-stage1", type=int, default=180)
    parser.add_argument("--hard-dispersal", type=int, default=40)
    parser.add_argument("--hard-corrupted", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standard Train positives + clean negatives
    train_base, train_audit = build_dataset_samples(
        args.train_root,
        dataset_tag="manual_train_v2",
        max_huddle_windows_per_clip=4,
        max_negatives_target=args.train_neg,
        seed=args.seed,
    )
    for item in train_base:
        item.setdefault("is_hard_negative", False)
        item.setdefault("sample_weight", 1.0)
        if not item.get("is_positive", False):
            item.setdefault("hard_neg_type", "clean_random")

    # 2. Train-only hard negatives (Stage-1 non-target, Dispersal 4.0-5.5s subwindows, corrupted subsets)
    hard_negs, hard_audit = mine_train_hard_negatives(
        args.train_root,
        seed=args.seed,
        max_stage1_nontarget=args.hard_stage1,
        max_dispersal_subwindows=args.hard_dispersal,
        max_corrupted_subsets=args.hard_corrupted,
    )
    train_samples = train_base + hard_negs

    # 3. Clean Val build (strictly identical to v1 821 samples; zero mining/tuning on Val)
    val_samples, val_audit = build_dataset_samples(
        args.val_root,
        dataset_tag="heuristic_val",
        max_huddle_windows_per_clip=1,
        max_negatives_target=args.val_neg,
        seed=args.seed + 1,
    )

    # 4. Strict Train-only physics stats on the 139 positive Train clips
    train_physics_stats = compute_train_physics_stats(args.train_root)

    # 5. Session overlap & sanity checks
    train_all_sessions = sorted({s["session_id"] for s in train_samples} | set(train_audit["sessions"]) | set(hard_audit["sessions"]))
    val_all_sessions = sorted({s["session_id"] for s in val_samples} | set(val_audit["sessions"]))
    overlap_sessions = sorted(set(train_all_sessions) & set(val_all_sessions))

    pos_train_sessions = {s["session_id"] for s in train_samples if s["is_positive"]}
    pos_val_sessions = {s["session_id"] for s in val_samples if s["is_positive"]}
    pos_overlap = sorted(pos_train_sessions & pos_val_sessions)

    if overlap_sessions or pos_overlap:
        raise RuntimeError(
            f"Session leakage detected! all_overlap={overlap_sessions}, pos_overlap={pos_overlap}"
        )

    train_label_counts = dict(Counter(s["label_name"] for s in train_samples))
    val_label_counts = dict(Counter(s["label_name"] for s in val_samples))

    with (out_dir / "train_samples.pkl").open("wb") as f:
        pickle.dump(train_samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "val_samples.pkl").open("wb") as f:
        pickle.dump(val_samples, f, protocol=pickle.HIGHEST_PROTOCOL)

    (out_dir / "train_physics_stats.json").write_text(
        json.dumps(train_physics_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    train_audit["sessions"] = train_all_sessions
    train_audit["hard_negatives"] = hard_audit
    train_audit["label_counts"] = train_label_counts
    val_audit["label_counts"] = val_label_counts

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "overlap_all_sessions": overlap_sessions,
        "overlap_positive_sessions": pos_overlap,
        "train_total_samples": len(train_samples),
        "val_total_samples": len(val_samples),
        "train_positive_samples": sum(1 for s in train_samples if s["is_positive"]),
        "train_negative_samples": sum(1 for s in train_samples if not s["is_positive"]),
        "train_hard_negative_samples": len(hard_negs),
        "train_label_counts": train_label_counts,
        "val_label_counts": val_label_counts,
        "train_audit": train_audit,
        "val_audit": val_audit,
    }
    (out_dir / "cache_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== GROUP V2 DATASET CACHE BUILT ===")
    print(f"Train samples: {len(train_samples)} (pos={summary['train_positive_samples']}, neg={summary['train_negative_samples']}, hard_neg={len(hard_negs)})")
    print(f"Train label counts: {train_label_counts}")
    print(f"Hard-negative breakdown: {hard_audit['breakdown']}")
    print(f"Hard-negative by folder: {hard_audit['by_folder']}")
    print(f"Val   samples: {len(val_samples)} | Val label counts: {val_label_counts}")
    print(f"Train physics clips: {train_physics_stats['total_positive_clips']}")
    print(f"Positive session overlap: {len(pos_overlap)} | All session overlap: {len(overlap_sessions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
