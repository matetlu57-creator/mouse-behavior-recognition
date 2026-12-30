"""Build clean v3 10 Hz dataset cache, unlabeled SSL pool, and Train physics stats (zero Val leakage)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_data import (
    LEGACY_TO_DATASET_NAME,
    build_dataset_samples,
    build_dataset_samples_v3,
    build_unlabeled_ssl_pool,
    compute_train_physics_stats,
    mine_train_hard_negatives_v3,
)


def _has_zero_end_sep(sample: dict) -> bool:
    """Check whether a negative sample has missing endpoint pairs resulting in de == 0.0."""
    c = sample["center_xy"].astype(np.float32)
    m = sample["valid_mask"].astype(bool)
    k_cnt, t_len = c.shape[:2]
    diff = c[:, None, :, :] - c[None, :, :, :]
    d_ij = np.linalg.norm(diff, axis=-1) * 4.75
    tri = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[..., None]
    pm = (m[:, None, :] & m[None, :, :]) & tri
    q = max(2, t_len // 4)
    st_vals = d_ij[:, :, :q][pm[:, :, :q]]
    en_vals = d_ij[:, :, -q:][pm[:, :, -q:]]
    return len(st_vals) == 0 or len(en_vals) == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clean v3 10 Hz subgroup dataset caches.")
    parser.add_argument("--train-root", default=r"F:\人工数据集")
    parser.add_argument("--val-root", default=r"F:\启发式数据集")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "group_v3" / "cache"))
    parser.add_argument("--train-neg", type=int, default=160)
    parser.add_argument("--val-neg", type=int, default=350)
    parser.add_argument("--hard-stage1", type=int, default=180)
    parser.add_argument("--hard-corrupted", type=int, default=40)
    parser.add_argument("--hard-short-sync", type=int, default=0)
    parser.add_argument("--hard-short-dispersing", type=int, default=0)
    parser.add_argument("--ssl-max", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean Train positives + clean negatives (filtered with _looks_like_unannotated_positive_v3)
    train_base, train_audit = build_dataset_samples_v3(
        args.train_root,
        dataset_tag="manual_train_v3",
        max_huddle_windows_per_clip=4,
        max_negatives_target=args.train_neg,
        seed=args.seed,
        apply_v3_neg_filter=True,
    )

    # 2. Clean Train-only hard negatives
    hard_negs, hard_audit = mine_train_hard_negatives_v3(
        args.train_root,
        seed=args.seed,
        max_stage1_nontarget=args.hard_stage1,
        max_corrupted_subsets=args.hard_corrupted,
        max_short_sync_negs=args.hard_short_sync,
        max_short_dispersing_negs=args.hard_short_dispersing,
    )
    train_samples = train_base + hard_negs

    missing_end_negs = [
        (s.get("clip_id"), s.get("hard_neg_type"))
        for s in train_samples
        if (not s.get("is_positive", False)) and _has_zero_end_sep(s)
    ]
    if missing_end_negs:
        raise RuntimeError(f"Found missing-endpoint negatives in v3 train cache: {missing_end_negs[:5]}")

    # 3. Unlabeled SSL pool strictly from Train clips (13 Train sessions only)
    ssl_samples, ssl_audit = build_unlabeled_ssl_pool(
        args.train_root,
        max_samples=args.ssl_max,
        seed=args.seed,
    )

    # 4. External Val build (must preserve exact clip_id & label_id parity with v1/v2 821 samples)
    val_samples, val_audit = build_dataset_samples(
        args.val_root,
        dataset_tag="heuristic_val",
        max_huddle_windows_per_clip=1,
        max_negatives_target=args.val_neg,
        seed=args.seed + 1,
    )
    for item in val_samples:
        item["label_name"] = LEGACY_TO_DATASET_NAME.get(item["label_name"], item["label_name"])

    v2_val_path = PROJECT_ROOT / "runs" / "group_v2" / "cache" / "val_samples.pkl"
    val_parity = None
    if v2_val_path.is_file():
        with v2_val_path.open("rb") as f:
            v2_val = pickle.load(f)
        val_parity = (
            [(s["clip_id"], int(s["label_id"])) for s in val_samples]
            == [(s["clip_id"], int(s["label_id"])) for s in v2_val]
        )
        if not val_parity:
            raise RuntimeError("External Val parity check against group_v2 failed!")

    # 5. Train-only physics stats keyed by exact dataset folder names
    raw_stats = compute_train_physics_stats(args.train_root)
    per_cls_ds = {
        LEGACY_TO_DATASET_NAME.get(k, k): v
        for k, v in raw_stats["per_class"].items()
    }
    train_physics_stats = {**raw_stats, "per_class": per_cls_ds}

    # 6. Zero-leakage overlap verification
    train_all_sessions = sorted(
        {s["session_id"] for s in train_samples}
        | {s["session_id"] for s in ssl_samples}
        | set(train_audit["sessions"])
        | set(hard_audit["sessions"])
        | set(ssl_audit["sessions"])
    )
    val_all_sessions = sorted({s["session_id"] for s in val_samples} | set(val_audit["sessions"]))
    overlap_sessions = sorted(set(train_all_sessions) & set(val_all_sessions))
    overlap_clips = sorted(
        ({s["clip_id"] for s in train_samples} | {s["clip_id"] for s in ssl_samples})
        & {s["clip_id"] for s in val_samples}
    )
    if overlap_sessions or overlap_clips:
        raise RuntimeError(f"Leakage detected! sessions={overlap_sessions}, clips={overlap_clips}")

    train_label_counts = dict(Counter(s["label_name"] for s in train_samples))
    val_label_counts = dict(Counter(s["label_name"] for s in val_samples))

    with (out_dir / "train_samples.pkl").open("wb") as f:
        pickle.dump(train_samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "ssl_samples.pkl").open("wb") as f:
        pickle.dump(ssl_samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "val_samples.pkl").open("wb") as f:
        pickle.dump(val_samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    (out_dir / "train_physics_stats.json").write_text(
        json.dumps(train_physics_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "overlap_all_sessions": overlap_sessions,
        "overlap_clip_ids": overlap_clips,
        "val_parity_with_v2": val_parity,
        "missing_endpoint_negatives": len(missing_end_negs),
        "train_total_samples": len(train_samples),
        "ssl_total_samples": len(ssl_samples),
        "val_total_samples": len(val_samples),
        "train_label_counts": train_label_counts,
        "val_label_counts": val_label_counts,
        "train_audit": {**train_audit, "sessions": train_all_sessions},
        "hard_negative_audit": hard_audit,
        "ssl_audit": ssl_audit,
        "val_audit": val_audit,
    }
    (out_dir / "cache_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== GROUP V3 DATASET CACHE BUILT ===")
    print(f"Train samples: {len(train_samples)} | labels={train_label_counts}")
    print(
        f"Hard negs: {hard_audit['breakdown']} | rejected_missing={hard_audit['rejected_missing_endpoints']} "
        f"rejected_pos={hard_audit['rejected_unannotated_pos']} rejected_same_src={hard_audit['rejected_same_source_pos']} "
        f"(base_neg_same_src={train_audit.get('rejected_same_source_pos', 0)})"
    )
    print(f"SSL unlabeled samples: {len(ssl_samples)} across {len(ssl_audit['sessions'])} Train sessions")
    print(f"Val samples: {len(val_samples)} | labels={val_label_counts} | parity={val_parity}")
    print(f"Session overlap: {len(overlap_sessions)} | Clip overlap: {len(overlap_clips)} | Missing-endpoint negs: {len(missing_end_negs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
