"""Export visually verified, slide-ready paired RAW + KEYPOINT photos, 3-panel slow-motion videos,
and a 6-in-1 master composite overview image from F:\\总数据集 and F:\\二次启发式数据集.

Covers 6 verified defect categories (2 examples each = 12 clips + 1 master composite):
  1. 01_keypoint_inversion                  — 关键点反转（头尾颠倒 / 单帧骤翻）
  2. 02_keypoint_misalignment               — 关键点错位（飘离鼠体至空地 / 跳至邻鼠）
  3. 03_keypoint_jitter                     — 关键点高频抖动（躯干静止但点位乱跳）
  4. 04_keypoint_missing                    — 关键点完全缺失（keypoints=[]）
  5. 05_camera_distance_projection          — 距相机距离致投影长度畸变（笼边站立）
  6. 06_static_head_turn                    — 静止原地扭头（非理毛，鼻尾距伪缩短）

Read-only on datasets. Writes outputs to reports/data_defect_examples/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOTAL_ROOT = Path(r"F:\总数据集")
HEUR2_ROOT = Path(r"F:\二次启发式数据集")
OUT_ROOT = PROJECT_ROOT / "reports" / "data_defect_examples"

FONT_REG_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD_PATH = Path(r"C:\Windows\Fonts\msyhbd.ttc")

# 0:nose, 1:left_ear, 2:right_ear, 3:neck, 4:left_hip, 5:right_hip, 6:tail_base
SKELETON_EDGES = [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (3, 6), (4, 6), (5, 6)]
KP_COLORS_BGR = [
    (60, 60, 255),    # 0 nose: bright red
    (255, 220, 60),   # 1 left_ear: cyan
    (255, 220, 60),   # 2 right_ear: cyan
    (255, 170, 40),   # 3 neck: sky blue
    (220, 200, 100),  # 4 left_hip: teal
    (220, 200, 100),  # 5 right_hip: teal
    (40, 235, 255),   # 6 tail_base: bright yellow
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = FONT_BOLD_PATH if (bold and FONT_BOLD_PATH.is_file()) else FONT_REG_PATH
    if path.is_file():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _put_zh_text(
    img_bgr: np.ndarray,
    text: str,
    xy: tuple[int, int],
    *,
    size: int = 16,
    color_rgb: tuple[int, int, int] = (238, 244, 255),
    bold: bool = False,
    bg_rgb: tuple[int, int, int] | None = None,
    pad: int = 4,
) -> np.ndarray:
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _load_font(size, bold=bold)
    if bg_rgb is not None:
        bbox = draw.textbbox(xy, text, font=font)
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=bg_rgb,
        )
    draw.text(xy, text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def _normalize_target_track(clip_dir: Path, forced_tid: int | None = None) -> dict[str, Any]:
    ann = json.loads((clip_dir / "annotation.json").read_text(encoding="utf-8-sig"))
    meta = json.loads((clip_dir / "metadata.json").read_text(encoding="utf-8-sig"))
    tr_raw = json.loads((clip_dir / "tracks.json").read_text(encoding="utf-8-sig"))

    cinfo = meta.get("clip", {})
    w = int(cinfo.get("width") or 1224)
    h = int(cinfo.get("height") or 1024)
    fps = float(cinfo.get("fps") or 30.0)
    frames_list = tr_raw if isinstance(tr_raw, list) else tr_raw.get("frames", [])
    fc = int(cinfo.get("frame_count") or len(frames_list))

    raw_nums = [int(it["frame"]) for it in frames_list if isinstance(it, dict) and "frame" in it]
    offset = min(raw_nums) if (raw_nums and min(raw_nums) > 0 and max(raw_nums) >= fc) else 0

    mids = [int(x) for x in (ann.get("mouse_ids") or [])]
    all_tids: set[int] = set()
    by_idx: dict[int, list[dict[str, Any]]] = {}
    for pos, it in enumerate(frames_list):
        if not isinstance(it, dict):
            continue
        fi = int(it.get("frame", pos)) - offset
        if 0 <= fi < fc:
            dets = it.get("detections") or []
            by_idx[fi] = dets
            for d in dets:
                if isinstance(d, dict) and "track_id" in d:
                    all_tids.add(int(d["track_id"]))

    tid = forced_tid if (forced_tid is not None and forced_tid in all_tids) else next((c for c in mids if c in all_tids), None)
    if tid is None:
        raise RuntimeError(f"Target track_id not found in {clip_dir}")

    boxes = np.full((fc, 4), np.nan, dtype=np.float32)
    kps = np.full((fc, 7, 3), np.nan, dtype=np.float32)
    box_det = np.zeros((fc,), dtype=bool)
    kp_present = np.zeros((fc,), dtype=bool)

    for fi in range(fc):
        for d in by_idx.get(fi, []):
            if int(d.get("track_id", -1)) == tid and d.get("box"):
                b = d["box"]
                boxes[fi] = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                box_det[fi] = True
                raw_kp = d.get("keypoints")
                if isinstance(raw_kp, list) and len(raw_kp) == 7:
                    arr = np.asarray(raw_kp, dtype=np.float32)
                    if arr.shape == (7, 3) and np.isfinite(arr).all():
                        kps[fi] = arr
                        kp_present[fi] = True
                break

    src_vid = str((meta.get("source") or {}).get("video_filename") or "")
    return {
        "clip_dir": clip_dir,
        "behavior": str(ann.get("behavior", "")),
        "tid": tid,
        "width": w,
        "height": h,
        "fps": fps,
        "fc": fc,
        "boxes": boxes,
        "kps": kps,
        "box_det": box_det,
        "kp_present": kp_present,
        "source_video": src_vid,
        "is_dark": ("dark" in src_vid.lower()) or ("dark" in clip_dir.name.lower()),
    }


def _compute_frame_stats(tr: dict[str, Any]) -> dict[str, Any]:
    fc = tr["fc"]
    boxes, kps, bdet, kp_ok = tr["boxes"], tr["kps"], tr["box_det"], tr["kp_present"]
    centers = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    bdiag = np.hypot(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    med_diag = float(np.nanmedian(bdiag[bdet])) if bdet.any() else 80.0

    heading = np.full((fc,), np.nan, dtype=np.float32)
    nt_dist = np.full((fc,), np.nan, dtype=np.float32)
    head_ang = np.full((fc,), np.nan, dtype=np.float32)
    kp_step = np.full((fc,), np.nan, dtype=np.float32)

    for fi in range(fc):
        if not kp_ok[fi]:
            continue
        p = kps[fi]
        if p[0, 2] > 0.3 and p[6, 2] > 0.3:
            v = p[0, :2] - p[6, :2]
            d = float(np.hypot(v[0], v[1]))
            nt_dist[fi] = d
            if d > 4.0:
                heading[fi] = math.degrees(math.atan2(float(v[1]), float(v[0])))
        if p[0, 2] > 0.3 and p[3, 2] > 0.3 and p[6, 2] > 0.3:
            v1 = p[3, :2] - p[6, :2]
            v2 = p[0, :2] - p[3, :2]
            n1, n2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
            if n1 > 4.0 and n2 > 4.0:
                head_ang[fi] = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))
        if fi > 0 and kp_ok[fi - 1]:
            cok = (p[:, 2] > 0.35) & (kps[fi - 1, :, 2] > 0.35)
            if cok.sum() >= 5:
                kp_step[fi] = float(np.max(np.linalg.norm(p[cok, :2] - kps[fi - 1, cok, :2], axis=-1)))

    return {
        "med_diag": med_diag,
        "heading": heading,
        "nt_dist": nt_dist,
        "head_ang": head_ang,
        "kp_step": kp_step,
        "centers": centers,
    }


def _read_video_frames(mp4_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    wanted = set(frame_indices)
    max_need = max(wanted)
    out: dict[int, np.ndarray] = {}
    fi = 0
    while fi <= max_need:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if fi in wanted:
            out[fi] = fr
        fi += 1
    cap.release()
    return out


def _nearest_valid_box(tr: dict[str, Any], fi: int) -> np.ndarray | None:
    if tr["box_det"][fi]:
        return tr["boxes"][fi]
    idx = np.flatnonzero(tr["box_det"])
    if len(idx) == 0:
        return None
    return tr["boxes"][int(idx[np.argmin(np.abs(idx - fi))])]


def _compute_crop_window(
    frame_shape: tuple[int, int],
    box: np.ndarray | None,
    kps: np.ndarray | None,
    zoom_mult: float = 2.6,
) -> tuple[int, int, int, int]:
    h, w = frame_shape
    if box is None or not np.isfinite(box).all():
        return 0, 0, w, h
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(145.0, max(x2 - x1, y2 - y1) * zoom_mult)
    if kps is not None:
        vpts = kps[kps[:, 2] > 0.25, :2]
        if len(vpts) > 0:
            side = max(side, float(np.max(np.abs(vpts - np.array([cx, cy])))) * 2.45)
    side = min(side, float(min(w, h)))
    sx = max(0.0, min(w - side, cx - 0.5 * side))
    sy = max(0.0, min(h - side, cy - 0.5 * side))
    ix1, iy1 = int(round(sx)), int(round(sy))
    ix2, iy2 = min(w, int(round(sx + side))), min(h, int(round(sy + side)))
    return ix1, iy1, ix2, iy2


def _render_panel(
    frame_bgr: np.ndarray,
    tr: dict[str, Any],
    fi: int,
    *,
    with_overlay: bool,
    zoom_crop: bool,
    target_w: int,
    target_h: int,
    zoom_mult: float = 2.6,
    fixed_crop: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    bdet = bool(tr["box_det"][fi])
    box = tr["boxes"][fi] if bdet else _nearest_valid_box(tr, fi)
    kp_ok = bool(tr["kp_present"][fi])
    kps = tr["kps"][fi] if kp_ok else None

    if zoom_crop:
        ix1, iy1, ix2, iy2 = fixed_crop if fixed_crop is not None else _compute_crop_window((h, w), box, kps, zoom_mult=zoom_mult)
        crop = frame_bgr[iy1:iy2, ix1:ix2]
        canvas = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        scale_x = target_w / max(ix2 - ix1, 1)
        scale_y = target_h / max(iy2 - iy1, 1)
        off_x, off_y = float(ix1), float(iy1)
        pad_x, pad_y = 0, 0
        lw_box, r_kp = 2, 5
    else:
        # Letterbox full frame neatly into (target_w, target_h)
        canvas = np.full((target_h, target_w, 3), (18, 14, 10), dtype=np.uint8)
        sc = min(target_w / w, target_h / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        pad_x = (target_w - nw) // 2
        pad_y = (target_h - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        scale_x = scale_y = sc
        off_x = off_y = 0.0
        lw_box, r_kp = 2, 3

    if not with_overlay:
        return canvas

    if bdet and box is not None and np.isfinite(box).all():
        bx1 = int(round((box[0] - off_x) * scale_x)) + pad_x
        by1 = int(round((box[1] - off_y) * scale_y)) + pad_y
        bx2 = int(round((box[2] - off_x) * scale_x)) + pad_x
        by2 = int(round((box[3] - off_y) * scale_y)) + pad_y
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (129, 185, 16), lw_box)

    if kp_ok and kps is not None:
        pts_px = []
        for ki in range(7):
            px = int(round((kps[ki, 0] - off_x) * scale_x)) + pad_x
            py = int(round((kps[ki, 1] - off_y) * scale_y)) + pad_y
            pts_px.append((px, py, float(kps[ki, 2])))
        for a, b in SKELETON_EDGES:
            if pts_px[a][2] > 0.2 and pts_px[b][2] > 0.2:
                cv2.line(canvas, (pts_px[a][0], pts_px[a][1]), (pts_px[b][0], pts_px[b][1]), (248, 189, 56), max(1, lw_box))
        for ki, (px, py, cf) in enumerate(pts_px):
            if cf <= 0.2:
                continue
            cv2.circle(canvas, (px, py), r_kp + 1, (15, 15, 15), -1)
            cv2.circle(canvas, (px, py), r_kp, KP_COLORS_BGR[ki], -1)
    elif bdet:
        canvas = _put_zh_text(
            canvas,
            "关键点缺失: keypoints=[]",
            (10, target_h - 32),
            size=15 if target_w >= 260 else 13,
            color_rgb=(255, 115, 115),
            bold=True,
            bg_rgb=(35, 10, 14),
        )
    return canvas


def _render_paired_strip(
    tr: dict[str, Any],
    keyframes: list[tuple[int, str]],
    title_zh: str,
    subtitle_zh: str,
    out_png: Path,
    *,
    lock_crop: bool = False,
) -> None:
    """Two-row slide strip:
    Row 1: 原始无关键点画面 (Full Raw + 3 Zoomed Raw)
    Row 2: 关键点标注画面   (Full Annotated + 3 Zoomed Annotated)
    """
    need = sorted({f for f, _ in keyframes})
    frames = _read_video_frames(tr["clip_dir"] / "clip.mp4", need)

    peak_f = keyframes[len(keyframes) // 2][0]
    fixed_crop = None
    if lock_crop and peak_f in frames:
        b = _nearest_valid_box(tr, peak_f)
        k = tr["kps"][peak_f] if tr["kp_present"][peak_f] else None
        fixed_crop = _compute_crop_window(frames[peak_f].shape[:2], b, k, zoom_mult=2.6)

    label_col_w = 54
    full_w, full_h = 370, 310
    zoom_w, zoom_h = 310, 310
    gap = 10
    header_h = 84
    footer_h = 36
    total_w = label_col_w + gap + full_w + gap + len(keyframes) * (zoom_w + gap)
    total_h = header_h + zoom_h + gap + zoom_h + footer_h
    board = np.full((total_h, total_w, 3), (22, 16, 12), dtype=np.uint8)

    board = _put_zh_text(board, title_zh, (16, 10), size=22, color_rgb=(245, 248, 255), bold=True)
    board = _put_zh_text(board, subtitle_zh, (16, 44), size=15, color_rgb=(172, 200, 228))

    row_specs = [
        (False, header_h, "原\n始\n无\n点", (65, 130, 95)),
        (True, header_h + zoom_h + gap, "关\n键\n点\n标\n注", (195, 125, 45)),
    ]

    for with_ov, y0, side_txt, badge_rgb in row_specs:
        # Left vertical row ribbon
        cv2.rectangle(board, (8, y0), (label_col_w - 4, y0 + zoom_h), (badge_rgb[2] // 3, badge_rgb[1] // 3, badge_rgb[0] // 3), -1)
        cv2.rectangle(board, (8, y0), (label_col_w - 4, y0 + zoom_h), (badge_rgb[2], badge_rgb[1], badge_rgb[0]), 2)
        lines = side_txt.split("\n")
        start_ty = y0 + (zoom_h - len(lines) * 26) // 2
        for li, ch in enumerate(lines):
            board = _put_zh_text(board, ch, (20, start_ty + li * 26), size=17, color_rgb=(245, 248, 255), bold=True)

        # Full cage panel
        if peak_f in frames:
            full_img = _render_panel(
                frames[peak_f], tr, peak_f,
                with_overlay=with_ov, zoom_crop=False,
                target_w=full_w, target_h=full_h,
            )
            fx0 = label_col_w + gap
            board[y0 : y0 + full_h, fx0 : fx0 + full_w] = full_img
            tag = f"全笼原始 (帧 {peak_f})" if not with_ov else f"全笼标注 (帧 {peak_f})"
            board = _put_zh_text(board, tag, (fx0 + 6, y0 + 6), size=14, color_rgb=(240, 248, 255), bold=True, bg_rgb=(14, 20, 32))

        # 3 Zoomed panels
        for idx_k, (kf, cap_lbl) in enumerate(keyframes):
            x0 = label_col_w + gap + full_w + gap + idx_k * (zoom_w + gap)
            if kf not in frames:
                continue
            z_img = _render_panel(
                frames[kf], tr, kf,
                with_overlay=with_ov, zoom_crop=True,
                target_w=zoom_w, target_h=zoom_h,
                zoom_mult=2.6, fixed_crop=fixed_crop,
            )
            board[y0 : y0 + zoom_h, x0 : x0 + zoom_w] = z_img
            prefix = "原始 | " if not with_ov else "关键点 | "
            board = _put_zh_text(board, prefix + cap_lbl, (x0 + 6, y0 + 6), size=13, color_rgb=(245, 248, 255), bold=True, bg_rgb=(14, 20, 32))

    legend = "图例：上排 = 原始无关键点照片  |  下排 = 叠加绿框与7关键点骨架（红点=鼻尖 nose，黄点=尾根 tail，青点=双耳/颈/双臀）"
    board = _put_zh_text(board, legend, (16, total_h - 28), size=14, color_rgb=(188, 204, 224))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(board, cv2.COLOR_BGR2RGB)).save(out_png)


def _render_paired_video(
    tr: dict[str, Any],
    stats: dict[str, Any],
    title_zh: str,
    out_mp4: Path,
    *,
    max_frames: int = 160,
    center_f: int | None = None,
) -> dict[str, Any]:
    """3-panel slow-motion MP4: Left = Full cage with box | Middle = RAW zoom (no keypoints) | Right = KEYPOINTS zoom."""
    fc = tr["fc"]
    if fc > max_frames:
        cf = center_f if center_f is not None else fc // 2
        st = max(0, min(fc - max_frames, cf - max_frames // 2))
        en = st + max_frames
    else:
        st, en = 0, fc

    frames = _read_video_frames(tr["clip_dir"] / "clip.mp4", list(range(st, en)))
    header_h = 52
    panel_h = 420
    full_w = 500
    zoom_w = 420
    gap = 8
    out_w = gap + full_w + gap + zoom_w + gap + zoom_w + gap
    out_h = header_h + panel_h + gap
    out_fps = 15.0

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
    if not vw.isOpened():
        raise RuntimeError(f"VideoWriter failed for {tmp_mp4}")

    written = 0
    for fi in range(st, en):
        fr = frames.get(fi)
        if fr is None:
            continue
        canvas = np.full((out_h, out_w, 3), (20, 15, 11), dtype=np.uint8)
        nt_val = stats["nt_dist"][fi]
        nt_s = f"{nt_val / max(stats['med_diag'], 1.0):.2f}" if np.isfinite(nt_val) else "N/A"
        hd_val = stats["heading"][fi]
        hd_s = f"{hd_val:+.0f}°" if np.isfinite(hd_val) else "N/A"
        ha_val = stats["head_ang"][fi]
        ha_s = f"{ha_val:.0f}°" if np.isfinite(ha_val) else "N/A"
        kp_s = f"{stats['kp_step'][fi]:.1f}px" if np.isfinite(stats["kp_step"][fi]) else "N/A"
        hud = f"{title_zh}  |  帧 {fi}/{fc-1} (0.5x慢放)  |  鼻尾比={nt_s}  朝向={hd_s}  颈折角={ha_s}  点跳={kp_s}"
        canvas = _put_zh_text(canvas, hud, (12, 14), size=16, color_rgb=(240, 246, 255), bold=True)

        p_full = _render_panel(fr, tr, fi, with_overlay=True, zoom_crop=False, target_w=full_w, target_h=panel_h)
        p_raw = _render_panel(fr, tr, fi, with_overlay=False, zoom_crop=True, target_w=zoom_w, target_h=panel_h, zoom_mult=2.6)
        p_ann = _render_panel(fr, tr, fi, with_overlay=True, zoom_crop=True, target_w=zoom_w, target_h=panel_h, zoom_mult=2.6)

        x1 = gap
        x2 = x1 + full_w + gap
        x3 = x2 + zoom_w + gap
        canvas[header_h : header_h + panel_h, x1 : x1 + full_w] = p_full
        canvas[header_h : header_h + panel_h, x2 : x2 + zoom_w] = p_raw
        canvas[header_h : header_h + panel_h, x3 : x3 + zoom_w] = p_ann

        canvas = _put_zh_text(canvas, "全笼定位", (x1 + 6, header_h + 6), size=14, bold=True, bg_rgb=(14, 20, 32))
        canvas = _put_zh_text(canvas, "原始画面（无关键点）", (x2 + 6, header_h + 6), size=14, color_rgb=(180, 250, 205), bold=True, bg_rgb=(14, 28, 20))
        canvas = _put_zh_text(canvas, "关键点叠加（有关键点）", (x3 + 6, header_h + 6), size=14, color_rgb=(255, 220, 150), bold=True, bg_rgb=(32, 22, 12))

        vw.write(canvas)
        written += 1
    vw.release()

    codec_used = "mp4v"
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-i", str(tmp_mp4),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 1024:
            tmp_mp4.unlink(missing_ok=True)
            codec_used = "h264"
        else:
            tmp_mp4.replace(out_mp4)
    else:
        tmp_mp4.replace(out_mp4)

    return {"frames_written": written, "codec": codec_used, "bytes": out_mp4.stat().st_size}


def _render_master_composite(cards: list[dict[str, Any]], out_png: Path) -> None:
    """Render all 6 verified defect types onto ONE crisp 3x2 slide-ready composite PNG.
    Every card displays 2 sub-columns (A & B) x 2 rows (Top = RAW without keypoints, Bottom = KEYPOINTS).
    """
    pan = 290
    inner_gap = 6
    card_pad = 12
    card_hdr = 66
    card_w = card_pad * 2 + pan * 2 + inner_gap
    card_h = card_hdr + pan * 2 + inner_gap + card_pad
    outer_gap = 16
    top_banner = 82
    bottom_legend = 44

    cols, rows = 3, 2
    W = outer_gap + cols * (card_w + outer_gap)
    H = top_banner + outer_gap + rows * (card_h + outer_gap) + bottom_legend
    board = np.full((H, W, 3), (18, 14, 10), dtype=np.uint8)

    board = _put_zh_text(
        board,
        "俯视小鼠行为识别六类典型数据与关键点障碍总览（每类均含：上排原始无标注 vs 下排关键点标注）",
        (20, 14),
        size=26,
        color_rgb=(245, 249, 255),
        bold=True,
    )
    board = _put_zh_text(
        board,
        "全部截取自 F:\\总数据集 与 F:\\二次启发式数据集 真实视频帧，已逐项人工视觉核验（排除框缩放误报与理毛误检）",
        (20, 50),
        size=16,
        color_rgb=(172, 200, 228),
    )

    accent_colors = [
        (235, 95, 95),   # 1 Inversion - coral red
        (245, 150, 60),  # 2 Misalignment - orange
        (235, 200, 65),  # 3 Jitter - amber yellow
        (190, 120, 245), # 4 Missing - violet
        (80, 185, 245),  # 5 Camera distance distortion - sky blue
        (90, 215, 150),  # 6 Static head turn - emerald
    ]

    for idx, card in enumerate(cards):
        r, c = idx // cols, idx % cols
        x0 = outer_gap + c * (card_w + outer_gap)
        y0 = top_banner + outer_gap + r * (card_h + outer_gap)
        acc_rgb = accent_colors[idx % len(accent_colors)]
        acc_bgr = (acc_rgb[2], acc_rgb[1], acc_rgb[0])

        # Card background & border
        cv2.rectangle(board, (x0, y0), (x0 + card_w, y0 + card_h), (30, 24, 19), -1)
        cv2.rectangle(board, (x0, y0), (x0 + card_w, y0 + card_h), acc_bgr, 2)
        # Header tint bar
        cv2.rectangle(board, (x0 + 2, y0 + 2), (x0 + card_w - 2, y0 + card_hdr - 2), (42, 34, 27), -1)

        board = _put_zh_text(board, card["title"], (x0 + 12, y0 + 8), size=19, color_rgb=acc_rgb, bold=True)
        board = _put_zh_text(board, card["sub"], (x0 + 12, y0 + 38), size=13, color_rgb=(205, 220, 238))

        # Render the 2 column slots (A & B), each with Top=RAW, Bottom=KEYPOINTS
        for s_idx, slot in enumerate(card["slots"]):
            tr = slot["tr"]
            fi = slot["frame"]
            zoom_crop = slot.get("zoom_crop", True)
            fixed_crop = slot.get("fixed_crop")
            frames = _read_video_frames(tr["clip_dir"] / "clip.mp4", [fi])
            if fi not in frames:
                continue
            fr = frames[fi]
            raw_p = _render_panel(
                fr, tr, fi, with_overlay=False, zoom_crop=zoom_crop,
                target_w=pan, target_h=pan, zoom_mult=slot.get("zoom_mult", 2.55), fixed_crop=fixed_crop,
            )
            ann_p = _render_panel(
                fr, tr, fi, with_overlay=True, zoom_crop=zoom_crop,
                target_w=pan, target_h=pan, zoom_mult=slot.get("zoom_mult", 2.55), fixed_crop=fixed_crop,
            )

            px = x0 + card_pad + s_idx * (pan + inner_gap)
            py_raw = y0 + card_hdr
            py_ann = py_raw + pan + inner_gap

            board[py_raw : py_raw + pan, px : px + pan] = raw_p
            board[py_ann : py_ann + pan, px : px + pan] = ann_p

            board = _put_zh_text(
                board, f"原始 | {slot['cap']}", (px + 5, py_raw + 5),
                size=12, color_rgb=(190, 255, 212), bold=True, bg_rgb=(14, 28, 20), pad=3,
            )
            board = _put_zh_text(
                board, f"关键点 | {slot['cap']}", (px + 5, py_ann + 5),
                size=12, color_rgb=(255, 226, 165), bold=True, bg_rgb=(34, 22, 12), pad=3,
            )

    legend = "图例：每张卡片上排 = 原始无关键点画面，下排 = 绿框+7关键点标注（红点 = 鼻尖 nose，黄点 = 尾根 tail，青点 = 双耳/颈/双臀）"
    board = _put_zh_text(board, legend, (20, H - 32), size=16, color_rgb=(195, 210, 230), bold=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(board, cv2.COLOR_BGR2RGB)).save(out_png)


def main() -> int:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 12 visually verified cases (2 per category x 6 categories)
    SPECS: list[dict[str, Any]] = [
        # --- 01 Keypoint Inversion ---
        {
            "cat_id": "01_keypoint_inversion",
            "cat_zh": "关键点反转（头尾颠倒）",
            "ds": "TOTAL",
            "clip_dir": TOTAL_ROOT / "Grooming" / "Grooming_WIN_20260919_19_28_18_Pro_part003_013270-013573",
            "tid": 1119,
            "keyframes": [(75, "翻转前 帧 75 (正常)"), (76, "骤翻 178° 帧 76 (鼻落尾根)"), (77, "帧 77 (持续颠倒)")],
            "center_f": 76,
            "lock_crop": True,
            "desc_zh": "单只静止鼠单帧朝向骤翻 178.0°：红鼻点跳到真实尾根，黄尾点跳到真实鼻尖 | TOTAL | Grooming | #1119",
        },
        {
            "cat_id": "01_keypoint_inversion",
            "cat_zh": "关键点反转（头尾颠倒）",
            "ds": "TOTAL",
            "clip_dir": TOTAL_ROOT / "Rearing" / "Rearing_WIN_20260918_10_05_46_Pro_part002_008889-009081",
            "tid": 1953,
            "keyframes": [(184, "反转状态 帧 184 (鼻在尾根)"), (185, "骤翻 175.5° 帧 185 (回正)"), (186, "帧 186 (正常朝向)")],
            "center_f": 185,
            "lock_crop": True,
            "desc_zh": "清晰长尾可见，帧 184 红鼻点错标在长尾根部、黄尾点标在头部，单帧翻转 175.5° | TOTAL | Rearing | #1953",
        },
        # --- 02 Keypoint Misalignment (TRUE anatomical misalignment, NOT tight bbox!) ---
        {
            "cat_id": "02_keypoint_misalignment",
            "cat_zh": "关键点错位（跳至邻鼠 / 悬空离体）",
            "ds": "TOTAL",
            "clip_dir": TOTAL_ROOT / "Grooming" / "Grooming_WIN_20260918_10_05_46_Pro_part002_033212-033366",
            "tid": 16659,
            "keyframes": [(73, "帧 73"), (75, "严重错位 帧 75 (鼻/耳跳到上方邻鼠)"), (77, "帧 77")],
            "center_f": 75,
            "lock_crop": True,
            "desc_zh": "目标鼠位于框中下部，红鼻与双耳跨过白色空地直接跳到上方另一只鼠身上（非框缩小） | TOTAL | Grooming | #16659",
        },
        {
            "cat_id": "02_keypoint_misalignment",
            "cat_zh": "关键点错位（悬空于地面 / 跨鼠错标）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Static" / "Static_clip-28611_000000-000049",
            "tid": 13,
            "keyframes": [(12, "帧 12"), (14, "严重错位 帧 14 (臀/尾悬空于地面)"), (16, "帧 16")],
            "center_f": 14,
            "lock_crop": True,
            "desc_zh": "上侧臀点与黄尾根完全悬空在鼠背上方灰色空地，红鼻向左侧拉扯到相邻小鼠 | HEUR2 | Static | #13",
        },
        # --- 03 Keypoint Jitter ---
        {
            "cat_id": "03_keypoint_jitter",
            "cat_zh": "关键点高频抖动（躯干静止点位乱跳）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Grooming" / "Grooming_clip-28717_000000-000040",
            "tid": 3,
            "keyframes": [(32, "帧 32 (鼠体不动)"), (33, "剧烈跳点 帧 33 (31.7px/帧)"), (34, "帧 34 (骨架持续乱跳)")],
            "center_f": 33,
            "lock_crop": True,
            "desc_zh": "亮场鼠体中心位移仅 0.27px/帧，关键点单帧剧烈跳变 31.7px（骨架瞬间塌缩错乱） | HEUR2 | Grooming | #3",
        },
        {
            "cat_id": "03_keypoint_jitter",
            "cat_zh": "关键点高频抖动（躯干静止点位乱跳）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Grooming" / "Grooming_clip-29591_000000-000044",
            "tid": 4,
            "keyframes": [(14, "帧 14 (单鼠静止)"), (15, "剧烈跳点 帧 15 (27.8px/帧)"), (16, "帧 16 (点位乱跳)")],
            "center_f": 15,
            "lock_crop": True,
            "desc_zh": "暗场单只静止鼠中心位移仅 0.23px/帧，关键点 P90 抖动 16.4px/帧、峰值 27.8px/帧 | HEUR2 | Grooming | #4",
        },
        # --- 04 Keypoint Missing ---
        {
            "cat_id": "04_keypoint_missing",
            "cat_zh": "关键点完全缺失（keypoints=[]）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Static" / "Static_clip-28542_000000-000136",
            "tid": 1,
            "keyframes": [(34, "帧 34 (鼠体清晰但无点)"), (68, "帧 68 (137/137帧缺失)"), (102, "帧 102 (全程无点)")],
            "center_f": 68,
            "lock_crop": True,
            "desc_zh": "亮场单鼠清晰无遮挡、绿框稳定存在，但 137/137 帧全部 keypoints=[] | HEUR2 | Static | #1",
        },
        {
            "cat_id": "04_keypoint_missing",
            "cat_zh": "关键点完全缺失（keypoints=[]）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Grooming" / "Grooming_clip-28448_000000-000171",
            "tid": 1,
            "keyframes": [(42, "帧 42 (无关键点)"), (86, "帧 86 (172/172帧缺失)"), (128, "帧 128 (全程无点)")],
            "center_f": 86,
            "lock_crop": True,
            "desc_zh": "亮场单鼠清晰可见、绿框稳定存在，但 172/172 帧全部 keypoints=[] | HEUR2 | Grooming | #1",
        },
        # --- 05 Camera Distance Projection Length Distortion ---
        {
            "cat_id": "05_camera_distance_projection",
            "cat_zh": "距相机距离致投影长度畸变（笼边站立）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Rearing" / "Rearing_clip-32104_000000-000053",
            "tid": 14,
            "keyframes": [(13, "帧 13 (贴壁起立)"), (26, "帧 26 (直立贴壁, 鼻尾比 0.74)"), (39, "帧 39 (持续站立)")],
            "center_f": 26,
            "lock_crop": False,
            "desc_zh": "亮场笼边真站立，因距摄像机距离与边缘视角产生投影长度畸变，俯视鼻尾比仍达 0.74 未明显缩短 | HEUR2 | #14",
        },
        {
            "cat_id": "05_camera_distance_projection",
            "cat_zh": "距相机距离致投影长度畸变（暗场笼边站立）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Rearing" / "Rearing_clip-29259_000000-000035",
            "tid": 9,
            "keyframes": [(8, "帧 8 (暗场起立)"), (17, "帧 17 (贴壁站立, 鼻尾比 0.69)"), (26, "帧 26 (持续站立)")],
            "center_f": 17,
            "lock_crop": False,
            "desc_zh": "暗场笼边直立贴壁，因距摄像机距离与视角引起投影长度畸变，俯视鼻尾比仍达 0.69 | HEUR2 | #9",
        },
        # --- 06 Static Head-Turn (TRUE static head-turn, visually verified NOT grooming) ---
        {
            "cat_id": "06_static_head_turn",
            "cat_zh": "静止原地扭头（未站立但鼻尾距伪缩短）",
            "ds": "HEUR2",
            "clip_dir": HEUR2_ROOT / "Static" / "Static_clip-30929_000000-000039",
            "tid": 11,
            "keyframes": [(2, "帧 2 (原地扭头 64°, 鼻尾比 0.59)"), (20, "帧 20 (缓慢回正)"), (39, "帧 39 (直身静止, 鼻尾比 0.86)")],
            "center_f": 20,
            "lock_crop": True,
            "desc_zh": "单鼠平趴静止非理毛，躯干尾根不动仅头颈侧转 64°，鼻尾比由 0.86 伪缩短至 0.59 易误判站立 | HEUR2 | #11",
        },
        {
            "cat_id": "06_static_head_turn",
            "cat_zh": "静止原地扭头（未站立但鼻尾距伪缩短）",
            "ds": "TOTAL",
            "clip_dir": TOTAL_ROOT / "Static" / "Static_clip-3276_000000-000051",
            "tid": 1,
            "keyframes": [(13, "帧 13 (原地扭头 66°, 鼻尾比 0.57)"), (32, "帧 32 (转回中)"), (51, "帧 51 (直身静止, 鼻尾比 0.81)")],
            "center_f": 32,
            "lock_crop": True,
            "desc_zh": "单鼠靠墙平趴静止非理毛，尾与臀部不动仅抬头侧转 66°，鼻尾比由 0.81 伪缩短至 0.57 | TOTAL | #1",
        },
    ]

    loaded_tracks: list[dict[str, Any]] = []
    manifest_items: list[dict[str, Any]] = []

    for idx, sp in enumerate(SPECS, start=1):
        tr = _normalize_target_track(sp["clip_dir"], forced_tid=sp["tid"])
        st = _compute_frame_stats(tr)
        loaded_tracks.append(tr)

        cat_dir = OUT_ROOT / sp["cat_id"]
        cid = sp["clip_dir"].name
        safe_stem = f"{idx:02d}_{sp['ds']}_{tr['behavior']}_{cid[:42]}"
        out_png = cat_dir / f"{safe_stem}.png"
        out_mp4 = cat_dir / f"{safe_stem}.mp4"

        title_zh = f"[{idx:02d}] {sp['cat_zh']}  ({sp['ds']} · {tr['behavior']})"
        _render_paired_strip(tr, sp["keyframes"], title_zh, sp["desc_zh"], out_png, lock_crop=sp["lock_crop"])
        vid_info = _render_paired_video(tr, st, f"[{idx:02d}] {sp['cat_zh']}", out_mp4, center_f=sp["center_f"])

        manifest_items.append(
            {
                "index": idx,
                "category_id": sp["cat_id"],
                "category_zh": sp["cat_zh"],
                "dataset": sp["ds"],
                "behavior": tr["behavior"],
                "clip_id": cid,
                "source_clip_dir": str(sp["clip_dir"]),
                "target_mouse_id": tr["tid"],
                "frame_count": tr["fc"],
                "is_dark": tr["is_dark"],
                "description_zh": sp["desc_zh"],
                "keyframes": sp["keyframes"],
                "photo_png": str(out_png),
                "video_mp4": str(out_mp4),
                "video_info": vid_info,
            }
        )
        print(f"[{idx:02d}/12] {sp['cat_id']} -> {out_png.name} & {out_mp4.name} ({vid_info['codec']}, {vid_info['bytes']//1024}KB)", flush=True)

    # Render the ONE 6-in-1 master composite overview image!
    # Helper to lock crop across 2 frames of the same clip so movement/jumps are visually unmistakable
    def _locked_crop_for(tr: dict[str, Any], fi: int, zoom_mult: float = 2.55) -> tuple[int, int, int, int]:
        frs = _read_video_frames(tr["clip_dir"] / "clip.mp4", [fi])
        b = _nearest_valid_box(tr, fi)
        k = tr["kps"][fi] if tr["kp_present"][fi] else None
        return _compute_crop_window(frs[fi].shape[:2], b, k, zoom_mult=zoom_mult)

    crop_inv = _locked_crop_for(loaded_tracks[0], 76, zoom_mult=2.45)
    crop_jit = _locked_crop_for(loaded_tracks[4], 33, zoom_mult=2.55)
    crop_ht = _locked_crop_for(loaded_tracks[10], 20, zoom_mult=2.45)

    composite_cards = [
        {
            "title": "1. 关键点反转（头尾颠倒）",
            "sub": "同一静止鼠单帧朝向骤翻 178°：红鼻跳至尾根、黄尾跳至鼻尖",
            "slots": [
                {"tr": loaded_tracks[0], "frame": 75, "cap": "翻转前 帧75(正常)", "fixed_crop": crop_inv},
                {"tr": loaded_tracks[0], "frame": 76, "cap": "骤翻后 帧76(头尾颠倒)", "fixed_crop": crop_inv},
            ],
        },
        {
            "title": "2. 关键点错位（跳至邻鼠 / 悬空离体）",
            "sub": "左: 鼻与双耳跨空地跳至上方邻鼠 | 右: 臀/尾悬空在空地、鼻拉向邻鼠",
            "slots": [
                {"tr": loaded_tracks[2], "frame": 75, "cap": "鼻/耳跨白地跳至邻鼠", "zoom_mult": 2.35},
                {"tr": loaded_tracks[3], "frame": 14, "cap": "臀/尾悬空+鼻拉向邻鼠", "zoom_mult": 2.45},
            ],
        },
        {
            "title": "3. 关键点高频抖动（躯干静止点位乱跳）",
            "sub": "鼠体位移仅 0.27px/帧，相邻 1 帧关键点跳变 31.7px、骨架骤塌",
            "slots": [
                {"tr": loaded_tracks[4], "frame": 32, "cap": "帧32 (躯干静止)", "fixed_crop": crop_jit},
                {"tr": loaded_tracks[4], "frame": 33, "cap": "帧33 (单帧跳变31.7px)", "fixed_crop": crop_jit},
            ],
        },
        {
            "title": "4. 关键点完全缺失（keypoints=[]）",
            "sub": "原始单鼠清晰无遮挡、绿框稳定存在，但整段 137~172 帧无任何关键点",
            "slots": [
                {"tr": loaded_tracks[6], "frame": 68, "cap": "静止单鼠 (137帧全缺)", "zoom_mult": 2.5},
                {"tr": loaded_tracks[7], "frame": 86, "cap": "理毛单鼠 (172帧全缺)", "zoom_mult": 2.5},
            ],
        },
        {
            "title": "5. 距相机距离致投影长度畸变（笼边站立）",
            "sub": "因距摄像机距离与视角引起投影长度畸变，直立贴壁后俯视鼻尾比仍 0.74",
            "slots": [
                {"tr": loaded_tracks[8], "frame": 26, "cap": "全笼边缘位置(距墙8.4%)", "zoom_crop": False},
                {"tr": loaded_tracks[8], "frame": 26, "cap": "笼边站立放大(鼻尾比0.74)", "zoom_mult": 2.55},
            ],
        },
        {
            "title": "6. 静止原地扭头（非理毛，鼻尾距伪缩短）",
            "sub": "平趴静止仅头颈侧转 64°（未站立非理毛），鼻尾比 0.86->0.59 易误判站立",
            "slots": [
                {"tr": loaded_tracks[10], "frame": 2, "cap": "原地扭头64°(鼻尾比0.59)", "fixed_crop": crop_ht},
                {"tr": loaded_tracks[10], "frame": 39, "cap": "回正直身(鼻尾比0.86)", "fixed_crop": crop_ht},
            ],
        },
    ]

    master_png = OUT_ROOT / "00_all_6_defects_overview.png"
    _render_master_composite(composite_cards, master_png)
    print(f"Rendered master composite: {master_png} ({master_png.stat().st_size // 1024}KB)", flush=True)

    # Save manifest & INDEX.md
    (OUT_ROOT / "manifest.json").write_text(
        json.dumps(
            {
                "master_overview_png": str(master_png),
                "total_examples": len(manifest_items),
                "items": manifest_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines = [
        "# 真实数据集关键点与视角障碍照片/视频证据库（6类合图 + 12组对照）",
        "",
        "全部素材均从 `F:\\总数据集` 与 `F:\\二次启发式数据集` 只读截取并经人工视觉复核：",
        "- **总览合图（6类合一，每类均含上排原始无关键点 + 下排关键点标注）**：[`00_all_6_defects_overview.png`](00_all_6_defects_overview.png)",
        "- **单案例静态图（12张）**：上排为**原始无关键点画面**，下排为**绿框 + 7关键点标注画面**（全笼 + 3关键帧放大）。",
        "- **单案例慢放视频（12条，0.5x）**：左 = 全笼定位，中 = **原始无关键点放大**，右 = **关键点标注放大**。",
        "",
        "| 序号 | 障碍类别 | 来源 | 标注行为 | 片段 ID | 核心实测现象 | 静态对照图 (原始+关键点) | 慢放对照视频 |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for it in manifest_items:
        rel_png = Path(it["photo_png"]).relative_to(OUT_ROOT).as_posix()
        rel_mp4 = Path(it["video_mp4"]).relative_to(OUT_ROOT).as_posix()
        md_lines.append(
            f"| {it['index']:02d} | {it['category_zh']} | {it['dataset']} | {it['behavior']} | "
            f"`{it['clip_id']}` | {it['description_zh']} | [照片]({rel_png}) | [视频]({rel_mp4}) |"
        )
    (OUT_ROOT / "INDEX.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Done. Exported 1 master overview + {len(manifest_items)} paired photos & videos -> {OUT_ROOT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
