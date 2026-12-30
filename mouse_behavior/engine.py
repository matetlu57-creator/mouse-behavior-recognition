"""Training/evaluation with explicit supervision and source-isolated splits."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import logging
import random
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import copy
import math

from .data import (ClipDataset, FEATURE_DIM, GROUP_CLASSES, INDIVIDUAL_CLASSES,
                   KEYPOINT_NAMES, collate_clips, feature_dim_for_version, read_json)
from .features_v2 import augment_sample_v2
from .losses import (group_set_loss, masked_bce_with_logits,
                     masked_focal_bce_with_logits, masked_temporal_tv_loss,
                     masked_temporal_max)
from .models.individual import build_individual_model

LOG = logging.getLogger(__name__)


def verify_sampling(time: torch.Tensor, config: dict, sample_name: str) -> None:
    """Reject incompatible time grids instead of claiming a fixed time context."""
    expected_fps = float(config.get("time", {}).get("expected_fps", 30.))
    tolerance = float(config.get("time", {}).get("fps_relative_tolerance", .05))
    if expected_fps <= 0 or not 0 <= tolerance < 1:
        raise ValueError("Invalid expected_fps or relative tolerance")
    dt = torch.diff(time)
    if len(dt):
        median = float(dt.median())
        if median <= 0 or abs(1 / median - expected_fps) / expected_fps > tolerance or float((dt - median).abs().max()) / median > tolerance:
            raise ValueError(f"{sample_name}: sampling differs from configured {expected_fps} Hz; use a verified common time grid, not silent frame deletion")


def dataset_provenance(dataset: ClipDataset) -> dict:
    sources = set()
    for entry in dataset.entries:
        metadata = read_json((dataset.base / entry["directory"]).resolve() / "metadata.json")
        sources.add(str(metadata["source"]["video_filename"]))
    return {"sessions": sorted({str(e["session_id"]) for e in dataset.entries}), "source_videos": sorted(sources)}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def feature_dim_for_config(config: dict) -> int:
    version = str(config.get("data", {}).get("feature_version", "v1"))
    return feature_dim_for_version(version)


def make_model(config: dict) -> nn.Module:
    task = config["task"]
    model_cfg = dict(config["model"])
    name = model_cfg.pop("name")
    if task == "individual":
        if str(name).strip().lower() in {"local_conformer_v3", "mstcn2_v3", "bigru_conv_v3"}:
            from .models.v3 import build_v3_model
            return build_v3_model(name, feature_dim_for_config(config), len(INDIVIDUAL_CLASSES), **model_cfg)
        return build_individual_model(name, feature_dim_for_config(config), len(INDIVIDUAL_CLASSES), **model_cfg)
    if task == "group":
        from .models.group import GroupBehaviorModel, GroupModelConfig
        if name not in {"skeletr_mouse_base", "skeletr_mouse_relative"}:
            raise ValueError(f"Unknown group model {name}")
        model_cfg["relative_geometry"] = name == "skeletr_mouse_relative"
        return GroupBehaviorModel(GroupModelConfig(**model_cfg))
    raise ValueError("task must be individual or group")


def move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        elif key == "group_targets":
            out[key] = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in target.items()}
                        for target in value]
        else:
            out[key] = value
    return out


def individual_window_logits(model: nn.Module, features: torch.Tensor, mask: torch.Tensor,
                             context_frames: int = 61, anchor_batch_size: int = 16,
                             eval_mask: torch.Tensor | None = None,
                             window_batch_size: int | None = None) -> torch.Tensor:
    """Use the same center-window context for TCN, BiLSTM and Transformer.

    The TCN fast path is mathematically equivalent when its receptive field fits
    inside the requested context. Other models evaluate center-aligned windows
    at active coordinates only (``mask & eval_mask`` when ``eval_mask`` is given).
    No sequence is shortened by dropping interior missing frames.
    """
    if context_frames < 1 or context_frames % 2 != 1 or anchor_batch_size < 1:
        raise ValueError("context_frames must be positive and odd; anchor_batch_size positive")
    if window_batch_size is not None and (isinstance(window_batch_size, bool) or int(window_batch_size) < 1):
        raise ValueError("window_batch_size must be a positive integer")
    if eval_mask is not None and eval_mask.shape != mask.shape:
        raise ValueError("eval_mask must match observation_mask shape [B, N, T]")
    receptive_field = getattr(model, "receptive_field", None)
    if receptive_field is not None:
        if receptive_field > context_frames:
            raise ValueError("TCN receptive field exceeds the common comparison context")
        return model(features, mask)
    b, n, t, channels = features.shape
    half = context_frames // 2
    active = mask if eval_mask is None else (mask & eval_mask.to(device=features.device, dtype=torch.bool))
    coords = active.nonzero(as_tuple=False)
    if coords.shape[0] == 0:
        probe = model(
            features.new_zeros((1, 1, context_frames, channels)),
            torch.zeros((1, 1, context_frames), dtype=torch.bool, device=features.device),
        )
        zero = probe.sum() * 0.0
        if features.requires_grad:
            zero = zero + features.reshape(-1)[:0].sum().to(probe.dtype)
        return probe.new_zeros((b, n, t, probe.shape[-1])) + zero

    padded = F.pad(features.permute(0, 1, 3, 2), (half, half)).permute(0, 1, 3, 2)
    padded_mask = F.pad(mask, (half, half), value=False)
    chunk_size = max(anchor_batch_size * 16, 256) if window_batch_size is None else int(window_batch_size)
    offsets = torch.arange(context_frames, device=features.device)
    pred_chunks = []
    for start in range(0, coords.shape[0], chunk_size):
        chunk = coords[start:start + chunk_size]
        win_t = chunk[:, 2].unsqueeze(1) + offsets.unsqueeze(0)
        win_features = padded[chunk[:, 0].unsqueeze(1), chunk[:, 1].unsqueeze(1), win_t].unsqueeze(1)
        win_mask = padded_mask[chunk[:, 0].unsqueeze(1), chunk[:, 1].unsqueeze(1), win_t].unsqueeze(1)
        pred_chunks.append(model(win_features, win_mask)[:, 0, half, :])
    preds = torch.cat(pred_chunks, dim=0)
    out = preds.new_zeros((b, n, t, preds.shape[-1]))
    return out.index_put((coords[:, 0], coords[:, 1], coords[:, 2]), preds)


def run_model(model: nn.Module, batch: dict, config: dict):
    if config["task"] == "individual":
        timing = config.get("time", {})
        if timing.get("window_mode", "window") == "full_sequence":
            if "vis_features" in batch:
                return model(batch["features"], batch["observation_mask"], vis_features=batch["vis_features"])
            return model(batch["features"], batch["observation_mask"])
        eval_mask = None
        if "frame_known" in batch and "clip_known" in batch and "granularity" in batch:
            mask = batch["observation_mask"]
            candidate = torch.zeros_like(mask, dtype=torch.bool)
            for i, granularity in enumerate(batch["granularity"]):
                if granularity == "clip_presence":
                    candidate[i] = batch["clip_known"][i].any(-1).unsqueeze(-1) & mask[i]
                else:
                    candidate[i] = batch["frame_known"][i].any(-1)
            if bool(candidate.any()):
                eval_mask = candidate
        return individual_window_logits(
            model,
            batch["features"],
            batch["observation_mask"],
            timing.get("context_frames", 61),
            timing.get("anchor_batch_size", 16),
            eval_mask=eval_mask,
            window_batch_size=timing.get("window_batch_size"),
        )
    return model(batch["xy"], batch["confidence"], batch["point_mask"], batch["time"],
                 batch["animal_mask"], time_mask=batch["time_mask"])


def compute_individual_loss(
    logits: torch.Tensor,
    batch: dict,
    loss_cfg: dict | None = None,
    auto_pos_weight: list[float] | None = None,
) -> tuple[torch.Tensor, int]:
    pooled, pooled_valid = masked_temporal_max(logits, batch["observation_mask"])
    numerator = logits.sum() * 0.
    count = 0
    cfg = loss_cfg or {}
    raw_pw = cfg.get("pos_weight")
    if raw_pw == "auto":
        pw = auto_pos_weight
    elif isinstance(raw_pw, (list, tuple)):
        pw = [float(x) for x in raw_pw]
    else:
        pw = float(raw_pw) if raw_pw is not None else None
    gamma = float(cfg.get("focal_gamma", 0.0))
    smooth = float(cfg.get("label_smoothing", 0.0))
    tv_weight = float(cfg.get("tv_weight", 0.0))
    use_v2_loss = bool(pw is not None or gamma > 0.0 or smooth > 0.0)

    for i, granularity in enumerate(batch["granularity"]):
        if granularity == "clip_presence":
            target = batch["clip_targets"][i]
            known_mask = batch["clip_known"][i] & pooled_valid[i, :, None]
            src_logits = pooled[i]
        else:
            target = batch["frame_targets"][i]
            known_mask = batch["frame_known"][i]
            src_logits = logits[i]
        if use_v2_loss:
            pw_tensor = (
                torch.tensor(pw, dtype=src_logits.dtype, device=src_logits.device)
                if isinstance(pw, (list, tuple))
                else pw
            )
            loss, known = masked_focal_bce_with_logits(
                src_logits, target, known_mask,
                pos_weight=pw_tensor, gamma=gamma, label_smoothing=smooth,
            )
        else:
            loss, known = masked_bce_with_logits(src_logits, target, known_mask)
        numerator = numerator + loss * known
        count += known
    total = numerator / max(1, count)
    if tv_weight > 0.0 and count > 0:
        total = total + tv_weight * masked_temporal_tv_loss(logits, batch["observation_mask"])
    return total, count


def _class_metrics(counts: np.ndarray, names: tuple[str, ...]) -> dict:
    results = {}
    f1s = []
    for name, (tp, fp, fn, support) in zip(names, counts.tolist()):
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        results[name] = {"precision": precision, "recall": recall, "f1": f1,
                         "tp": int(tp), "fp": int(fp), "fn": int(fn), "known_count": int(support)}
        if support:
            f1s.append(f1)
    return {"classes": results, "macro_f1_known_classes": float(np.mean(f1s)) if f1s else None}


def individual_counts(logits: torch.Tensor, batch: dict, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    # Clip and frame units are reported separately, never mixed into one F1.
    frame_counts = np.zeros((2, 4), np.int64)
    clip_counts = np.zeros((2, 4), np.int64)
    pooled, valid = masked_temporal_max(logits, batch["observation_mask"])
    for i, granularity in enumerate(batch["granularity"]):
        if granularity == "clip_presence":
            prediction = pooled[i].sigmoid() >= threshold
            target, known, counts = batch["clip_targets"][i] > .5, batch["clip_known"][i] & valid[i, :, None], clip_counts
        else:
            prediction = logits[i].sigmoid() >= threshold
            target, known, counts = batch["frame_targets"][i] > .5, batch["frame_known"][i], frame_counts
        for k in range(2):
            p, y, m = prediction[..., k], target[..., k], known[..., k]
            counts[k] += [int((p & y & m).sum()), int((p & ~y & m).sum()),
                          int((~p & y & m).sum()), int(m.sum())]
    return frame_counts, clip_counts


def decode_groups(output: dict, index: int, ids: list[int], threshold: float = .5) -> list[dict]:
    """One window's predictions; query numbers are not persistent group IDs."""
    presence = output["presence_logits"][index].sigmoid().detach().cpu()
    member = output["member_logits"][index, :, :len(ids)].sigmoid().detach().cpu()
    behavior = output["behavior_logits"][index].sigmoid().detach().cpu()
    mouse_mask = output.get("mouse_mask")
    observed = mouse_mask[index, :len(ids)].detach().cpu() if mouse_mask is not None else torch.ones(len(ids), dtype=torch.bool)
    query_mask = output.get("query_mask")
    valid_q = query_mask[index].detach().cpu() if query_mask is not None else torch.ones(len(presence), dtype=torch.bool)
    groups = []
    for q in range(len(presence)):
        if not bool(valid_q[q]) or float(presence[q]) < threshold:
            continue
        selected = (member[q] >= threshold) & observed
        members = [ids[j] for j in range(len(ids)) if bool(selected[j])]
        if len(members) < 3:
            continue
        behaviors = [name for k, name in enumerate(GROUP_CLASSES) if float(behavior[q, k]) >= threshold]
        if not behaviors:
            continue
        groups.append({"query_index": q, "mouse_ids": members, "presence_probability": float(presence[q]),
                       "behaviors": behaviors,
                       "behavior_probabilities": dict(zip(GROUP_CLASSES, map(float, behavior[q].tolist()))),
                       "member_probabilities": {str(tid): float(member[q, j]) for j, tid in enumerate(ids) if bool(observed[j])}})
    return groups


def group_counts(output: dict, batch: dict, threshold: float, jaccard_threshold: float = .5) -> tuple[np.ndarray, int]:
    counts = np.zeros((4, 4), np.int64)
    evaluated = 0
    for i, target in enumerate(batch["group_targets"]):
        if not target["complete"] or not target["sample_valid"]:
            continue
        evaluated += 1
        predicted = decode_groups(output, i, batch["ids"][i], threshold)
        member = target["members"].detach().cpu().numpy() > .5
        labels = target["behaviors"].detach().cpu().numpy() > .5
        known = target["behavior_mask"].detach().cpu().numpy()
        for k, name in enumerate(GROUP_CLASSES):
            truth_sets = [{batch["ids"][i][j] for j in np.flatnonzero(row) if j < len(batch["ids"][i])}
                          for row, positive, valid in zip(member, labels[:, k], known[:, k]) if positive and valid]
            pred_sets = [set(g["mouse_ids"]) for g in predicted if name in g["behaviors"]]
            matches = 0
            if truth_sets and pred_sets:
                sim = np.array([[len(a & b) / max(1, len(a | b)) for b in pred_sets] for a in truth_sets])
                rows, cols = linear_sum_assignment(-((sim >= jaccard_threshold).astype(float) * (min(sim.shape) + 1) + sim))
                matches = sum(sim[r, c] >= jaccard_threshold for r, c in zip(rows, cols))
            counts[k] += [matches, len(pred_sets) - matches, len(truth_sets) - matches, 1]
    return counts, evaluated


def preflight(dataset: ClipDataset, config: dict, *, training: bool) -> dict:
    positives, negatives = np.zeros(2, np.int64), np.zeros(2, np.int64)
    groups = supervised_groups = complete_samples = 0
    ignored: set[str] = set()
    group_positive, group_negative = np.zeros(4, np.int64), np.zeros(4, np.int64)
    for i in range(len(dataset)):
        s = dataset[i]
        ignored.update(s["ignored_behaviors"])
        verify_sampling(s["time"], config, s["sample_id"])
        y, m = ((s["clip_targets"], s["clip_known"]) if s["granularity"] == "clip_presence"
                else (s["frame_targets"], s["frame_known"]))
        for k in range(2):
            positives[k] += int(((y[..., k] > .5) & m[..., k]).sum())
            negatives[k] += int(((y[..., k] <= .5) & m[..., k]).sum())
        g = s["group_target"]
        groups += len(g["members"])
        supervised_groups += int(g["behavior_mask"].sum())
        complete_samples += int(g["complete"])
        for k in range(4):
            group_positive[k] += int(((g["behaviors"][:, k] > .5) & g["behavior_mask"][:, k]).sum())
            group_negative[k] += int(((g["behaviors"][:, k] <= .5) & g["behavior_mask"][:, k]).sum())
        if config["task"] == "group":
            if s["granularity"] != "event_span" and (len(g["members"]) or g["complete"]):
                raise ValueError("Group center-time training requires event_span annotations with verified timing/membership; clip presence alone cannot supervise the center")
            if s["anchor_frame"] != (s["features"].shape[1] - 1) // 2:
                raise ValueError("This group version uses the window center; recenter the input instead of setting an arbitrary anchor_frame")
            if len(g["members"]) > config["model"].get("num_queries", 6):
                raise ValueError("More annotated groups than configured group queries")
    result = {"samples": len(dataset), "positive_counts": positives.tolist(), "negative_counts": negatives.tolist(),
              "group_count": groups, "known_group_behavior_labels": supervised_groups,
              "complete_group_samples": complete_samples, "ignored_behaviors": sorted(ignored)}
    result["group_positive_counts"] = group_positive.tolist()
    result["group_negative_counts"] = group_negative.tolist()
    if config["task"] == "individual":
        if (positives + negatives).sum() == 0:
            raise ValueError(f"No known labels for grooming/rear_climb. Other behaviors (e.g. Attack) are UNKNOWN, not negatives. Details: {result}")
        if training and ((positives == 0) | (negatives == 0)).any():
            raise ValueError(f"Training both individual classes requires verified positives AND negatives for each class. Add reviewed coverage; do not relabel Attack automatically. Details: {result}")
    elif groups == 0 and complete_samples == 0:
        raise ValueError(f"No group supervision: supply group members and behaviors, or explicitly reviewed empty-group windows. Details: {result}")
    elif training and (groups == 0 or complete_samples == 0):
        raise ValueError("Group training requires positive groups and at least some exhaustively reviewed windows for presence negatives")
    elif training and ((group_positive == 0) | (group_negative == 0)).any():
        raise ValueError(f"Training all four group behaviors requires positives and known negatives for each. Do not report untrained classes as learned. Details: {result}")
    return result


def compute_auto_pos_weight(preflight_result: dict, max_weight: float = 3.0) -> list[float]:
    pos = preflight_result["positive_counts"]
    neg = preflight_result["negative_counts"]
    weights = []
    for p, n in zip(pos, neg):
        ratio = math.sqrt(max(1, n) / max(1, p))
        weights.append(float(min(max_weight, max(1.0, ratio))))
    return weights


def _epoch_lr_factor(epoch_idx: int, total_epochs: int, sched_cfg: dict | None, base_lr: float) -> float:
    if not sched_cfg or sched_cfg.get("name") != "cosine":
        return 1.0
    warmup = int(sched_cfg.get("warmup_epochs", 0))
    min_lr = float(sched_cfg.get("min_lr", 1e-5))
    min_ratio = min(1.0, max(0.0, min_lr / max(base_lr, 1e-12)))
    if warmup > 0 and epoch_idx < warmup:
        return float(epoch_idx + 1) / float(warmup)
    denom = max(1, total_epochs - warmup)
    progress = min(1.0, max(0.0, float(epoch_idx - warmup) / float(denom)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def epoch(model: nn.Module, loader: DataLoader, config: dict, device: torch.device,
          optimizer: torch.optim.Optimizer | None = None,
          auto_pos_weight: list[float] | None = None) -> dict:
    model.train(optimizer is not None)
    losses = []
    weighted_loss, supervised_total = 0., 0
    group_totals = {key: [0., 0] for key in ("presence", "member", "behavior")}
    frame_counts, clip_counts = np.zeros((2, 4), np.int64), np.zeros((2, 4), np.int64)
    set_counts = np.zeros((4, 4), np.int64)
    evaluated_groups = 0
    threshold = float(config.get("threshold", .5))
    loss_cfg = config.get("loss")
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()
    with context:
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            output = run_model(model, batch, config)
            if config["task"] == "individual":
                loss, count = compute_individual_loss(output, batch, loss_cfg=loss_cfg, auto_pos_weight=auto_pos_weight)
                fc, cc = individual_counts(output.detach(), batch, threshold)
                frame_counts += fc
                clip_counts += cc
            else:
                loss, stats = group_set_loss(output, batch["group_targets"])
                count = stats["supervised_count"]
                gc, evaluated = group_counts(output, batch, threshold)
                set_counts += gc
                evaluated_groups += evaluated
            if count == 0:
                continue
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite training/validation loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            losses.append(float(loss.detach()))
            if config["task"] == "individual":
                weighted_loss += float(loss.detach()) * count
                supervised_total += count
            else:
                for key in group_totals:
                    component_count = stats[f"{key}_count"]
                    group_totals[key][0] += stats[f"loss_{key}"] * component_count
                    group_totals[key][1] += component_count
    if not losses:
        raise ValueError("No valid supervised batches; check masks and labels")
    report: dict[str, Any] = {"mean_supervised_batch_loss": float(np.mean(losses)), "supervised_batches": len(losses)}
    report["loss"] = weighted_loss / max(1, supervised_total) if config["task"] == "individual" else sum(v[0] / max(1, v[1]) for v in group_totals.values())
    if config["task"] == "individual":
        report["frame_metrics"] = _class_metrics(frame_counts, INDIVIDUAL_CLASSES)
        report["clip_presence_metrics"] = _class_metrics(clip_counts, INDIVIDUAL_CLASSES)
    else:
        report["group_membership_aware_metrics"] = _class_metrics(set_counts, GROUP_CLASSES)
        report["fully_annotated_evaluation_windows"] = evaluated_groups
        report["member_jaccard_threshold"] = .5
    return report


def train(config_path: str | Path, manifest: str | Path, output_dir: str | Path,
          device_name: str = "cpu") -> dict:
    config = read_json(Path(config_path))
    seed_everything(int(config.get("seed", 42)))
    torch.set_num_threads(int(config.get("cpu_threads", 2)))
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; install the correct GPU PyTorch build or use --device cpu")
    train_data = ClipDataset(manifest, "train", config.get("data"))
    val_data = ClipDataset(manifest, "val", config.get("data"))
    checked = {"train": preflight(train_data, config, training=True), "val": preflight(val_data, config, training=False)}
    provenance = {"train": dataset_provenance(train_data), "val": dataset_provenance(val_data),
                  "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest()}
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "best.pt").exists():
        raise FileExistsError("Output already contains best.pt; use a new run directory")
    (output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "preflight.json").write_text(json.dumps(checked, ensure_ascii=False, indent=2), encoding="utf-8")
    batch_size = int(config.get("batch_size", 2))
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_clips)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_clips)
    model = make_model(config).to(device)
    optim = config.get("optimizer", {})
    base_lr = float(optim.get("lr", 1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr,
                                 weight_decay=float(optim.get("weight_decay", 1e-4)))
    total_epochs = int(config.get("epochs", 100))
    sched_cfg = config.get("scheduler")
    selection_metric = str(config.get("selection_metric", "val_loss"))
    auto_pw = compute_auto_pos_weight(checked["train"]) if config["task"] == "individual" else None
    best_score = float("inf") if selection_metric == "val_loss" else -float("inf")
    best_loss, stale, completed = float("inf"), 0, 0
    feat_dim = feature_dim_for_config(config)
    for number in range(total_epochs):
        factor = _epoch_lr_factor(number, total_epochs, sched_cfg, base_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = base_lr * factor
        tr = epoch(model, train_loader, config, device, optimizer, auto_pos_weight=auto_pw)
        va = epoch(model, val_loader, config, device, auto_pos_weight=auto_pw)
        row = {"epoch": number + 1, "lr": optimizer.param_groups[0]["lr"], "train": tr, "val": va}
        with (output_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        LOG.info("epoch=%d train_loss=%.5f val_loss=%.5f", number + 1,
                 tr["loss"], va["loss"])
        completed = number + 1
        # Default selection criterion is stated explicitly; no test-set tuning.
        if selection_metric == "val_macro_f1":
            score = float((va.get("frame_metrics") or {}).get("macro_f1_known_classes") or 0.0)
            improved = score > best_score
        else:
            score = float(va["loss"])
            improved = score < best_score
        if va["loss"] < best_loss:
            best_loss = float(va["loss"])
        if improved:
            best_score, stale = score, 0
            checkpoint = {"format_version": 1, "trained": True, "model_state": copy.deepcopy(model.state_dict()),
                          "config": config, "epoch": number + 1, "selection": selection_metric,
                          "validation": va, "keypoint_names": list(KEYPOINT_NAMES), "feature_dim": feat_dim,
                          "dataset_provenance": provenance,
                          "classes": list(INDIVIDUAL_CLASSES if config["task"] == "individual" else GROUP_CLASSES)}
            torch.save(checkpoint, output_dir / "best.pt")
        else:
            stale += 1
        if stale >= int(config.get("patience", 15)):
            break
    if completed == 0:
        raise ValueError("epochs must be at least 1")
    return {"completed_epochs": completed, "best_validation_loss": best_loss, "checkpoint": str(output_dir / "best.pt")}


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("trained") is not True:
        raise ValueError("Not a trained checkpoint produced by this package")
    expected_dim = feature_dim_for_config(checkpoint["config"]) if checkpoint["config"]["task"] == "individual" else FEATURE_DIM
    if checkpoint.get("keypoint_names") != list(KEYPOINT_NAMES) or checkpoint.get("feature_dim") != expected_dim:
        raise ValueError("Checkpoint's keypoint/feature contract does not match this adapter")
    model = make_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval(), checkpoint


def evaluate(checkpoint_path: str | Path, manifest: str | Path, split: str = "test",
             device_name: str = "cpu") -> dict:
    device = torch.device(device_name)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    dataset = ClipDataset(manifest, split, config.get("data"))
    if split in {"val", "test"}:
        current = dataset_provenance(dataset)
        provenance = checkpoint.get("dataset_provenance")
        if not provenance:
            raise ValueError("Checkpoint lacks recording provenance; cannot verify evaluation isolation")
        for original_split in (("train", "val") if split == "test" else ("train",)):
            for key in ("sessions", "source_videos"):
                overlap = set(current[key]) & set(provenance[original_split][key])
                if overlap:
                    raise ValueError(f"Evaluation leakage: {key} overlap checkpoint {original_split}: {sorted(overlap)}")
    preflight(dataset, config, training=False)
    loader = DataLoader(dataset, batch_size=int(config.get("batch_size", 2)), collate_fn=collate_clips)
    return epoch(model, loader, config, device)
