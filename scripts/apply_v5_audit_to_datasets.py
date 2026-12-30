"""Apply human-reviewed V5 185-clip audit decisions to F:\\总数据集 and F:\\二次启发式数据集.

Safety & Reversibility Guarantees:
  - Creates timestamped .bak backups of all 3 manifest files BEFORE any modification.
  - Never permanently deletes videos: 'discard' and unclassified 'other' clips are moved
    outside dataset roots into F:\\export_project_2_19858_dedup_archive\\v5_audit_185_sync_20261226\\.
  - Relabels (grooming/rear_climb/static) move clip folders to Grooming/Rearing/Static,
    update annotation.json['behavior'] with full v5_audit_provenance, and keep overlapping
    20261110 clips synchronized across BOTH F:\\总数据集 and F:\\二次启发式数据集.
  - Verifies clip.mp4 SHA-256 before/after every move and runs full disk-vs-manifest parity
    checks after writing manifests atomically.
  - Exports reviews/v5_audit_206/v6_audit_overrides.json (for instant Colab V6 training on
    the existing Drive archive) and reports/v5_audit_185_dataset_update_receipt.json.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOTAL_ROOT = Path(r"F:\总数据集")
HEUR2_ROOT = Path(r"F:\二次启发式数据集")
DECISIONS_PATH = PROJECT_ROOT / "reviews" / "v5_audit_206" / "decisions.json"
QUEUE_PATH = PROJECT_ROOT / "reviews" / "v5_audit_206" / "audit_queue.json"
OVERRIDES_OUT = PROJECT_ROOT / "reviews" / "v5_audit_206" / "v6_audit_overrides.json"
RECEIPT_OUT = PROJECT_ROOT / "reports" / "v5_audit_185_dataset_update_receipt.json"
ARCHIVE_BASE = Path(r"F:\export_project_2_19858_dedup_archive\v5_audit_185_sync_20261226")
V5_RUN_ROOT = PROJECT_ROOT / "runs" / "v5_unified"

STAMP = "20261226"
LABEL_TO_FOLDER = {
    "grooming": "Grooming",
    "rear_climb": "Rearing",
    "static": "Static",
}
LABEL_TO_4WAY = {"grooming": 0, "rear_climb": 1, "static": 2, "other": 3}
SOCIAL_BEHAVIORS = frozenset(
    {
        "Approach",
        "Dispersal",
        "Snout-head_contact",
        "Snout-rear_contact",
        "Attack",
        "Chasing",
        "Group locomotion",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _disk_behavior_counts_and_bytes(root: Path) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    total_b = 0
    for bdir in sorted(p for p in root.iterdir() if p.is_dir()):
        cdirs = [c for c in bdir.iterdir() if c.is_dir()]
        counts[bdir.name] = len(cdirs)
        for c in cdirs:
            total_b += _dir_bytes(c)
    return counts, total_b


def _move_clip_verified(src_dir: Path, dst_dir: Path) -> dict[str, Any]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source clip dir missing: {src_dir}")
    if dst_dir.exists():
        raise FileExistsError(f"Destination already exists: {dst_dir}")
    mp4_src = src_dir / "clip.mp4"
    if not mp4_src.is_file():
        raise FileNotFoundError(f"Missing clip.mp4 in {src_dir}")
    sha_before = _sha256_file(mp4_src)
    n_bytes = _dir_bytes(src_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_dir), str(dst_dir))
    sha_after = _sha256_file(dst_dir / "clip.mp4")
    if sha_before != sha_after:
        raise IOError(f"SHA-256 mismatch after move {src_dir} -> {dst_dir}: {sha_before} != {sha_after}")
    return {"mp4_sha256": sha_after, "bytes": n_bytes}


def _update_annotation_relabel(
    clip_dir: Path,
    *,
    old_behavior: str,
    new_behavior: str,
    rec: dict[str, Any],
    applied_at: str,
    mirrored_from: str | None,
) -> None:
    ann_path = clip_dir / "annotation.json"
    ann = json.loads(ann_path.read_text(encoding="utf-8-sig"))
    ann["behavior"] = new_behavior
    ann["screening_status"] = "human_confirmed"
    ann["requires_review"] = False
    ann["v5_audit_provenance"] = {
        "source": "v5_audit_185_human_review",
        "previous_behavior": old_behavior,
        "new_behavior": new_behavior,
        "audit_idx": int(rec["idx"]),
        "sample_uid": rec["sample_uid"],
        "action": rec["action"],
        "note": rec.get("note", ""),
        "reviewed_at": rec.get("saved_at", ""),
        "applied_at": applied_at,
        "mirrored_from": mirrored_from,
    }
    _atomic_write_json(ann_path, ann)


def _compute_post_audit_v5_metrics(overrides_by_uid: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact V5 fusion_ens2 OOF metrics before vs after applying audited labels."""
    z1_path = V5_RUN_ROOT / "v5_route1_multimodal_deploy.zip"
    z2_path = V5_RUN_ROOT / "v5_route2_vision_deploy.zip"
    if not z1_path.is_file() or not z2_path.is_file():
        return {"available": False}
    with zipfile.ZipFile(z1_path, "r") as z1:
        r1_oof = torch.load(io.BytesIO(z1.read(next(n for n in z1.namelist() if "oof_ens2" in n))), map_location="cpu", weights_only=False)
    with zipfile.ZipFile(z2_path, "r") as z2:
        r2_oof = torch.load(io.BytesIO(z2.read(next(n for n in z2.namelist() if "oof_convnext" in n))), map_location="cpu", weights_only=False)
    r2_map = {r["sample_uid"]: r for r in r2_oof}

    def _eval_subset(rows: list[tuple[int, np.ndarray]]) -> dict[str, Any]:
        y = np.array([a for a, _ in rows], dtype=np.int64)
        P = np.stack([b for _, b in rows], axis=0)
        pr = np.argmax(P, axis=1)
        out_cls: dict[str, Any] = {}
        f1s, prs, ps, rs = [], [], [], []
        for ci, cname in enumerate(("grooming", "rear_climb", "static")):
            yb = (y == ci).astype(int)
            pb = (pr == ci).astype(int)
            p_v = float(precision_score(yb, pb, zero_division=0))
            r_v = float(recall_score(yb, pb, zero_division=0))
            f_v = float(f1_score(yb, pb, zero_division=0))
            pr_v = float(average_precision_score(yb, P[:, ci]))
            out_cls[cname] = {"precision": round(p_v, 4), "recall": round(r_v, 4), "f1": round(f_v, 4), "pr_auc": round(pr_v, 4)}
            ps.append(p_v)
            rs.append(r_v)
            f1s.append(f_v)
            prs.append(pr_v)
        return {
            "clips": len(rows),
            "macro_3target": {
                "precision": round(float(np.mean(ps)), 4),
                "recall": round(float(np.mean(rs)), 4),
                "f1": round(float(np.mean(f1s)), 4),
                "pr_auc": round(float(np.mean(prs)), 4),
            },
            "classes": out_cls,
        }

    before_all, after_all = [], []
    before_indiv, after_indiv = [], []
    before_clean, after_clean = [], []
    for r1 in r1_oof:
        uid = str(r1["sample_uid"])
        p1 = np.asarray(r1["probs_frame"], dtype=np.float64).mean(0)
        p2 = np.asarray(r2_map[uid]["probs_frame"], dtype=np.float64).mean(0)
        pf = 0.60 * p1 + 0.40 * p2
        y_old = int(r1["label_4way"])
        beh = str(r1["behavior"])
        is_social = beh in SOCIAL_BEHAVIORS
        is_clean = bool(r1.get("in_v4_val_ood_clean", False))

        before_all.append((y_old, pf))
        if not is_social:
            before_indiv.append((y_old, pf))
        if is_clean:
            before_clean.append((y_old, pf))

        ov = overrides_by_uid.get(uid)
        if ov is None:
            y_new = y_old
            keep = True
        elif ov["final_label"] in ("discard", "other"):
            # Both discard and unclassified-other are quarantined from active individual classes
            keep = False
            y_new = -1
        else:
            y_new = LABEL_TO_4WAY[ov["final_label"]]
            keep = True

        if keep:
            after_all.append((y_new, pf))
            if not is_social:
                after_indiv.append((y_new, pf))
            if is_clean:
                after_clean.append((y_new, pf))

    return {
        "available": True,
        "note": "Same frozen V5 fusion_ens2 OOF predictions evaluated before vs after cleaning the 76 audited bad labels (zero retraining yet).",
        "unified_all_before": _eval_subset(before_all),
        "unified_all_after": _eval_subset(after_all),
        "pure_individual_before": _eval_subset(before_indiv),
        "pure_individual_after": _eval_subset(after_indiv),
        "val_ood_clean_before": _eval_subset(before_clean),
        "val_ood_clean_after": _eval_subset(after_clean),
    }


def apply_audit(*, dry_run: bool = False) -> dict[str, Any]:
    dec_payload = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
    q_payload = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    decs: dict[str, dict[str, Any]] = dec_payload["decisions"]
    q_by_uid = {it["sample_uid"]: it for it in q_payload["items"]}

    if len(decs) != len(q_by_uid):
        raise RuntimeError(f"Expected all {len(q_by_uid)} items reviewed, found {len(decs)}")

    applied_at = datetime.now(timezone.utc).isoformat()

    total_manifest_path = TOTAL_ROOT / "dataset_manifest.json"
    heur2_manifest_path = HEUR2_ROOT / "dataset_manifest.json"
    heur2_csv_path = HEUR2_ROOT / "manifest.csv"

    total_manifest = json.loads(total_manifest_path.read_text(encoding="utf-8"))
    heur2_manifest = json.loads(heur2_manifest_path.read_text(encoding="utf-8"))
    with heur2_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        heur2_fieldnames = list(rd.fieldnames or [])
        heur2_rows = list(rd)

    tot_by_cid: dict[str, list[dict[str, Any]]] = {}
    for c in total_manifest["clips"]:
        tot_by_cid.setdefault(c["clip_id"], []).append(c)
    heur2_by_cid: dict[str, list[dict[str, Any]]] = {}
    for r in heur2_rows:
        heur2_by_cid.setdefault(r["clip_id"], []).append(r)

    # Build deterministic execution plan + V6 overrides table
    overrides_by_uid: dict[str, dict[str, Any]] = {}
    overrides_by_roi: dict[str, dict[str, Any]] = {}
    overrides_by_sess_cid: dict[str, dict[str, Any]] = {}
    total_ops: list[dict[str, Any]] = []
    heur2_ops: list[dict[str, Any]] = []

    for uid, rec in sorted(decs.items(), key=lambda kv: int(kv[1]["idx"])):
        it = q_by_uid[uid]
        fl = rec["final_label"]
        orig = rec["orig_4way_name"]
        ov_entry = {
            "idx": int(rec["idx"]),
            "sample_uid": uid,
            "roi_key": rec["roi_key"],
            "dataset": rec["dataset"],
            "session_id": rec["session_id"],
            "clip_id": rec["clip_id"],
            "orig_behavior": rec["orig_behavior"],
            "orig_4way_name": orig,
            "pred_4way_name": rec["pred_4way_name"],
            "action": rec["action"],
            "final_label": fl,
            "final_4way": LABEL_TO_4WAY.get(fl, -1),
            "changed": fl != orig,
            "quarantined": fl in ("discard", "other"),
            "note": rec.get("note", ""),
            "reviewed_at": rec.get("saved_at", ""),
        }
        overrides_by_uid[uid] = ov_entry
        overrides_by_roi[rec["roi_key"]] = ov_entry
        overrides_by_sess_cid[f"{rec['session_id']}::{rec['clip_id']}"] = ov_entry

        if fl == orig:
            continue

        cid = rec["clip_id"]
        ds = rec["dataset"]
        targets: list[tuple[str, str | None]] = [(ds, None)]
        if ds == "TOTAL" and cid in heur2_by_cid:
            targets.append(("HEUR2", "TOTAL"))
        elif ds == "HEUR2" and cid in tot_by_cid:
            targets.append(("TOTAL", "HEUR2"))

        for tds, mirrored_from in targets:
            root = TOTAL_ROOT if tds == "TOTAL" else HEUR2_ROOT
            entries = (tot_by_cid if tds == "TOTAL" else heur2_by_cid).get(cid, [])
            if len(entries) != 1:
                raise RuntimeError(f"Expected 1 entry for {tds}::{cid}, found {len(entries)}")
            ent = entries[0]
            old_beh = ent["behavior"]
            old_rel = ent["rel_path"]
            src_dir = root / old_rel
            if not src_dir.is_dir():
                raise FileNotFoundError(f"Missing clip dir on disk: {src_dir}")

            if fl in LABEL_TO_FOLDER:
                new_beh = LABEL_TO_FOLDER[fl]
                if new_beh == old_beh:
                    continue
                new_rel = f"{new_beh}/{cid}"
                dst_dir = root / new_rel
                if dst_dir.exists():
                    raise FileExistsError(f"Relabel collision: {dst_dir}")
                op = {
                    "op": "relabel",
                    "dataset": tds,
                    "mirrored_from": mirrored_from,
                    "idx": int(rec["idx"]),
                    "sample_uid": uid,
                    "clip_id": cid,
                    "old_behavior": old_beh,
                    "new_behavior": new_beh,
                    "old_rel_path": old_rel,
                    "new_rel_path": new_rel,
                    "src_dir": str(src_dir),
                    "dst_dir": str(dst_dir),
                    "rec": rec,
                }
            else:
                bucket = "discard" if fl == "discard" else "other_unclassified"
                ds_cn = "总数据集" if tds == "TOTAL" else "二次启发式数据集"
                dst_dir = ARCHIVE_BASE / ds_cn / bucket / old_beh / cid
                if dst_dir.exists():
                    raise FileExistsError(f"Archive collision: {dst_dir}")
                op = {
                    "op": f"quarantine_{bucket}",
                    "dataset": tds,
                    "mirrored_from": mirrored_from,
                    "idx": int(rec["idx"]),
                    "sample_uid": uid,
                    "clip_id": cid,
                    "old_behavior": old_beh,
                    "new_behavior": None,
                    "old_rel_path": old_rel,
                    "new_rel_path": None,
                    "src_dir": str(src_dir),
                    "dst_dir": str(dst_dir),
                    "rec": rec,
                }
            (total_ops if tds == "TOTAL" else heur2_ops).append(op)

    post_metrics = _compute_post_audit_v5_metrics(overrides_by_uid)

    if dry_run:
        return {
            "dry_run": True,
            "total_reviewed": len(decs),
            "total_ops_summary": dict(Counter(o["op"] for o in total_ops)),
            "heur2_ops_summary": dict(Counter(o["op"] for o in heur2_ops)),
            "heur2_mirrored_count": sum(1 for o in heur2_ops if o["mirrored_from"] == "TOTAL"),
            "post_audit_v5_metrics": post_metrics,
        }

    # --- 1. Create immutable backups BEFORE any mutation ---
    bak_total = TOTAL_ROOT / f"dataset_manifest.before_v5_audit_185_{STAMP}.json.bak"
    bak_heur2_json = HEUR2_ROOT / f"dataset_manifest.before_v5_audit_185_{STAMP}.json.bak"
    bak_heur2_csv = HEUR2_ROOT / f"manifest.before_v5_audit_185_{STAMP}.csv.bak"
    for src, dst in [
        (total_manifest_path, bak_total),
        (heur2_manifest_path, bak_heur2_json),
        (heur2_csv_path, bak_heur2_csv),
    ]:
        if not dst.exists():
            shutil.copy2(src, dst)

    total_before_clips = len(total_manifest["clips"])
    heur2_before_clips = len(heur2_rows)
    total_before_counts, _ = _disk_behavior_counts_and_bytes(TOTAL_ROOT)
    heur2_before_counts, _ = _disk_behavior_counts_and_bytes(HEUR2_ROOT)

    # --- 2. Execute verified moves for F:\总数据集 ---
    total_receipt_ops: list[dict[str, Any]] = []
    tot_relabel_map: dict[str, dict[str, Any]] = {}
    tot_remove_cids: set[str] = set()
    for op in total_ops:
        info = _move_clip_verified(Path(op["src_dir"]), Path(op["dst_dir"]))
        if op["op"] == "relabel":
            _update_annotation_relabel(
                Path(op["dst_dir"]),
                old_behavior=op["old_behavior"],
                new_behavior=op["new_behavior"],
                rec=op["rec"],
                applied_at=applied_at,
                mirrored_from=op["mirrored_from"],
            )
            tot_relabel_map[op["clip_id"]] = op
        else:
            _atomic_write_json(
                Path(op["dst_dir"]) / "v5_audit_archive_note.json",
                {
                    "reason": op["op"],
                    "previous_rel_path": op["old_rel_path"],
                    "audit_idx": op["idx"],
                    "sample_uid": op["sample_uid"],
                    "final_label": op["rec"]["final_label"],
                    "note": op["rec"].get("note", ""),
                    "reviewed_at": op["rec"].get("saved_at", ""),
                    "archived_at": applied_at,
                    "mp4_sha256": info["mp4_sha256"],
                },
            )
            tot_remove_cids.add(op["clip_id"])
        total_receipt_ops.append({k: v for k, v in op.items() if k != "rec"} | info)

    # Update F:\总数据集\dataset_manifest.json
    new_tot_clips: list[dict[str, Any]] = []
    for c in total_manifest["clips"]:
        cid = c["clip_id"]
        if cid in tot_remove_cids:
            continue
        if cid in tot_relabel_map:
            op = tot_relabel_map[cid]
            c = dict(c)
            c["behavior"] = op["new_behavior"]
            c["rel_path"] = op["new_rel_path"]
        new_tot_clips.append(c)
    total_manifest["clips"] = new_tot_clips

    tot_after_counts, tot_after_bytes = _disk_behavior_counts_and_bytes(TOTAL_ROOT)
    # Recompute per_behavior counts from manifest entries (source breakdown + merged_total)
    src_per_beh: dict[str, Counter] = {}
    for c in new_tot_clips:
        b = c["behavior"]
        sd = str(c.get("source_dataset", ""))
        src_per_beh.setdefault(b, Counter())[sd] += 1

    for b, binfo in total_manifest["per_behavior"].items():
        cnt_disk = tot_after_counts.get(b, 0)
        sc = src_per_beh.get(b, Counter())
        binfo["merged_total"] = cnt_disk
        for sd_key, field in [("A", "from_A"), ("B", "from_B"), ("C", "from_C"), ("D", "from_D"), ("FN21_REVIEW", "from_FN21_REVIEW")]:
            if field in binfo or sc.get(sd_key, 0) > 0:
                binfo[field] = int(sc.get(sd_key, 0))

    total_manifest["totals"]["final_clips"] = len(new_tot_clips)
    total_manifest["totals"]["total_bytes"] = tot_after_bytes
    total_manifest["totals"]["total_gb"] = round(tot_after_bytes / 1e9, 3)
    total_manifest["updated_at"] = applied_at
    total_manifest.setdefault("cleanup_history", []).append(
        {
            "cleaned_at": applied_at,
            "stamp": STAMP,
            "rule": "v5_audit_185_human_review_sync: relabel confirmed individual mislabels; archive discard & unclassified-other",
            "before_final_clips": total_before_clips,
            "after_final_clips": len(new_tot_clips),
            "relabel_count": len(tot_relabel_map),
            "quarantined_count": len(tot_remove_cids),
            "manifest_backup": str(bak_total),
            "archive_dir": str(ARCHIVE_BASE / "总数据集"),
            "relabeled_items": [
                {"clip_id": o["clip_id"], "from": o["old_behavior"], "to": o["new_behavior"], "idx": o["idx"]}
                for o in total_receipt_ops
                if o["op"] == "relabel"
            ],
            "removed_rel_paths": [o["old_rel_path"] for o in total_receipt_ops if o["op"] != "relabel"],
        }
    )
    _atomic_write_json(total_manifest_path, total_manifest)

    # --- 3. Execute verified moves for F:\二次启发式数据集 ---
    heur2_receipt_ops: list[dict[str, Any]] = []
    h2_relabel_map: dict[str, dict[str, Any]] = {}
    h2_remove_cids: set[str] = set()
    for op in heur2_ops:
        info = _move_clip_verified(Path(op["src_dir"]), Path(op["dst_dir"]))
        if op["op"] == "relabel":
            _update_annotation_relabel(
                Path(op["dst_dir"]),
                old_behavior=op["old_behavior"],
                new_behavior=op["new_behavior"],
                rec=op["rec"],
                applied_at=applied_at,
                mirrored_from=op["mirrored_from"],
            )
            h2_relabel_map[op["clip_id"]] = op
        else:
            _atomic_write_json(
                Path(op["dst_dir"]) / "v5_audit_archive_note.json",
                {
                    "reason": op["op"],
                    "previous_rel_path": op["old_rel_path"],
                    "audit_idx": op["idx"],
                    "sample_uid": op["sample_uid"],
                    "final_label": op["rec"]["final_label"],
                    "mirrored_from": op["mirrored_from"],
                    "note": op["rec"].get("note", ""),
                    "reviewed_at": op["rec"].get("saved_at", ""),
                    "archived_at": applied_at,
                    "mp4_sha256": info["mp4_sha256"],
                },
            )
            h2_remove_cids.add(op["clip_id"])
        heur2_receipt_ops.append({k: v for k, v in op.items() if k != "rec"} | info)

    # Update F:\二次启发式数据集\manifest.csv
    new_heur2_rows: list[dict[str, Any]] = []
    for r in heur2_rows:
        cid = r["clip_id"]
        if cid in h2_remove_cids:
            continue
        if cid in h2_relabel_map:
            op = h2_relabel_map[cid]
            r = dict(r)
            r["behavior"] = op["new_behavior"]
            r["clip_uid"] = f"{op['new_behavior']}__{cid}"
            r["rel_path"] = op["new_rel_path"]
        new_heur2_rows.append(r)
    _atomic_write_csv(heur2_csv_path, heur2_fieldnames, new_heur2_rows)

    # Update F:\二次启发式数据集\dataset_manifest.json
    h2_after_counts, h2_after_bytes = _disk_behavior_counts_and_bytes(HEUR2_ROOT)
    for b, binfo in heur2_manifest["per_behavior"].items():
        binfo["final_count"] = int(h2_after_counts.get(b, 0))
    heur2_manifest["totals"]["final_clips"] = len(new_heur2_rows)
    heur2_manifest["totals"]["final_non_empty_behaviors"] = sum(1 for v in h2_after_counts.values() if v > 0)
    heur2_manifest["totals"]["total_bytes"] = h2_after_bytes
    heur2_manifest["totals"]["total_gb"] = round(h2_after_bytes / 1e9, 2)
    heur2_manifest["updated_at"] = applied_at
    heur2_manifest.setdefault("dedup_history", []).append(
        {
            "cleaned_at": applied_at,
            "stamp": STAMP,
            "rule": "v5_audit_185_human_review_sync: relabel confirmed individual mislabels + sync 7 overlapping 20261110 clips from TOTAL; archive discard & unclassified-other",
            "archive_dir": str(ARCHIVE_BASE / "二次启发式数据集"),
            "manifest_backup": str(bak_heur2_json),
            "csv_backup": str(bak_heur2_csv),
            "before_final_clips": heur2_before_clips,
            "after_final_clips": len(new_heur2_rows),
            "relabel_count": len(h2_relabel_map),
            "quarantined_count": len(h2_remove_cids),
            "mirrored_from_total": sum(1 for o in heur2_receipt_ops if o["mirrored_from"] == "TOTAL"),
            "relabeled_items": [
                {"clip_id": o["clip_id"], "from": o["old_behavior"], "to": o["new_behavior"], "idx": o["idx"], "mirrored_from": o["mirrored_from"]}
                for o in heur2_receipt_ops
                if o["op"] == "relabel"
            ],
            "removed_rel_paths": [o["old_rel_path"] for o in heur2_receipt_ops if o["op"] != "relabel"],
        }
    )
    _atomic_write_json(heur2_manifest_path, heur2_manifest)

    # --- 4. Post-Update Disk-vs-Manifest Hard Integrity Verification ---
    tot_disk_sum = sum(tot_after_counts.values())
    assert tot_disk_sum == len(new_tot_clips), f"TOTAL disk ({tot_disk_sum}) != manifest ({len(new_tot_clips)})"
    for c in new_tot_clips:
        cdir = TOTAL_ROOT / c["rel_path"]
        assert (cdir / "clip.mp4").is_file(), f"Missing TOTAL clip.mp4: {cdir}"
        if c["clip_id"] in tot_relabel_map:
            ann = json.loads((cdir / "annotation.json").read_text(encoding="utf-8-sig"))
            assert ann["behavior"] == c["behavior"], f"TOTAL ann mismatch for {c['clip_id']}"

    h2_disk_sum = sum(h2_after_counts.values())
    assert h2_disk_sum == len(new_heur2_rows), f"HEUR2 disk ({h2_disk_sum}) != manifest.csv ({len(new_heur2_rows)})"
    for r in new_heur2_rows:
        cdir = HEUR2_ROOT / r["rel_path"]
        assert (cdir / "clip.mp4").is_file(), f"Missing HEUR2 clip.mp4: {cdir}"
        if r["clip_id"] in h2_relabel_map:
            ann = json.loads((cdir / "annotation.json").read_text(encoding="utf-8-sig"))
            assert ann["behavior"] == r["behavior"], f"HEUR2 ann mismatch for {r['clip_id']}"

    # Verify all 7 mirrored 20261110 clips agree across TOTAL and HEUR2
    new_tot_by_cid = {c["clip_id"]: c["behavior"] for c in new_tot_clips}
    new_h2_by_cid = {r["clip_id"]: r["behavior"] for r in new_heur2_rows}
    for op in heur2_receipt_ops:
        if op["mirrored_from"] == "TOTAL":
            cid = op["clip_id"]
            if op["op"] == "relabel":
                assert new_tot_by_cid.get(cid) == new_h2_by_cid.get(cid) == op["new_behavior"], f"Mirror mismatch {cid}"
            else:
                assert cid not in new_tot_by_cid and cid not in new_h2_by_cid, f"Mirror quarantine leak {cid}"

    # --- 5. Export V6 Override Table & Full Receipt ---
    overrides_payload = {
        "schema_version": "v6_audit_overrides_v1",
        "created_at": applied_at,
        "source_decisions_path": str(DECISIONS_PATH),
        "total_reviewed": len(decs),
        "keep_original_count": int(dec_payload["keep_original_count"]),
        "relabeled_count": int(dec_payload["relabeled_count"]),
        "discard_count": int(dec_payload["discard_count"]),
        "other_unclassified_count": sum(1 for v in overrides_by_uid.values() if v["final_label"] == "other" and v["changed"]),
        "by_sample_uid": overrides_by_uid,
        "by_roi_key": overrides_by_roi,
        "by_session_clip_id": overrides_by_sess_cid,
    }
    _atomic_write_json(OVERRIDES_OUT, overrides_payload)

    receipt = {
        "schema_version": "v5_audit_185_dataset_update_receipt_v1",
        "applied_at": applied_at,
        "integrity_verified": True,
        "archive_base": str(ARCHIVE_BASE),
        "backups": {
            "total_manifest": str(bak_total),
            "heur2_manifest_json": str(bak_heur2_json),
            "heur2_manifest_csv": str(bak_heur2_csv),
        },
        "v6_overrides_path": str(OVERRIDES_OUT),
        "total_dataset": {
            "before_clips": total_before_clips,
            "after_clips": len(new_tot_clips),
            "before_counts_3target": {k: total_before_counts.get(k, 0) for k in ("Grooming", "Rearing", "Static", "Moving")},
            "after_counts_3target": {k: tot_after_counts.get(k, 0) for k in ("Grooming", "Rearing", "Static", "Moving")},
            "ops_summary": dict(Counter(o["op"] for o in total_receipt_ops)),
            "operations": total_receipt_ops,
        },
        "heur2_dataset": {
            "before_clips": heur2_before_clips,
            "after_clips": len(new_heur2_rows),
            "before_counts_3target": {k: heur2_before_counts.get(k, 0) for k in ("Grooming", "Rearing", "Static", "Moving")},
            "after_counts_3target": {k: h2_after_counts.get(k, 0) for k in ("Grooming", "Rearing", "Static", "Moving")},
            "ops_summary": dict(Counter(o["op"] for o in heur2_receipt_ops)),
            "mirrored_from_total": sum(1 for o in heur2_receipt_ops if o["mirrored_from"] == "TOTAL"),
            "operations": heur2_receipt_ops,
        },
        "post_audit_v5_metrics": post_metrics,
    }
    _atomic_write_json(RECEIPT_OUT, receipt)

    return {
        "ok": True,
        "integrity_verified": True,
        "total_dataset": {k: v for k, v in receipt["total_dataset"].items() if k != "operations"},
        "heur2_dataset": {k: v for k, v in receipt["heur2_dataset"].items() if k != "operations"},
        "v6_overrides_path": str(OVERRIDES_OUT),
        "receipt_path": str(RECEIPT_OUT),
        "archive_base": str(ARCHIVE_BASE),
        "post_audit_v5_metrics": post_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    res = apply_audit(dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
