"""Local read-only web UI for rapid human auditing of the 206 V5 high-confidence flagged clips.

Features:
  - Zero-copy HTTP Range (206) streaming of original H.264 clip.mp4 files (read-only allowlist).
  - Side-by-side Full-Cage Canvas overlay (target mouse highlight + skeleton) AND live 3.2x Zoomed
    target-mouse close-up canvas (preserving cage wall context) at native 30 FPS.
  - Frame-level probability timeline showing Fusion probabilities across the clip.
  - 1-key rapid decisions (1=Grooming, 2=Rearing, 3=Static, 4=Other, 5=Discard/Ambiguous,
    K=Keep Original, A=Accept Model Prediction), Undo (Z), Auto-Advance, filtering & session grouping.
  - Atomic saves to <review_dir>/decisions.json + append-only history.jsonl + V6 override export.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import urlparse

DEFAULT_REVIEW_DIR = Path(__file__).resolve().parents[1] / "reviews" / "v5_audit_206"
DEFAULT_PORT = 8785

VALID_ACTIONS = {
    "grooming",
    "rear_climb",
    "static",
    "other",
    "discard",
    "keep_original",
    "accept_model",
}
LABEL_TO_4WAY = {"grooming": 0, "rear_climb": 1, "static": 2, "other": 3}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>V5 纯个体错题人工复核台（185 段 · 已移出社交片段）</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b1018;
    --panel: #121a26;
    --panel-2: #182233;
    --border: #263449;
    --text: #e6edf7;
    --muted: #93a4bc;
    --accent: #38bdf8;
    --g: #22c55e;
    --r: #f59e0b;
    --s: #60a5fa;
    --o: #a78bfa;
    --d: #ef4444;
    --ok: #10b981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 8px 14px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 15px;
  }
  .badge {
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    font-weight: 600;
  }
  .badge.ok { color: var(--ok); border-color: rgba(16,185,129,0.45); background: rgba(16,185,129,0.12); }
  .progress-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    flex: 1;
    max-width: 440px;
  }
  .progress-bar {
    flex: 1;
    height: 8px;
    background: #1f2b3d;
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #38bdf8, #10b981);
    transition: width 0.2s ease;
  }
  .header-actions {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  button {
    font: inherit;
    color: var(--text);
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s, transform 0.05s;
  }
  button:hover { background: #213047; border-color: #3b5272; }
  button:active { transform: translateY(1px); }
  button:focus-visible, select:focus-visible, input:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  .layout {
    display: grid;
    grid-template-columns: 300px 1fr;
    flex: 1;
    min-height: 0;
  }
  aside {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .filters {
    padding: 10px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .filter-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }
  select {
    width: 100%;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 6px;
    font-size: 12px;
  }
  .list {
    flex: 1;
    overflow-y: auto;
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .item-row {
    width: 100%;
    text-align: left;
    padding: 7px 8px;
    border-radius: 7px;
    background: transparent;
    border: 1px solid transparent;
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 12px;
  }
  .item-row:hover { background: var(--panel-2); }
  .item-row.active {
    background: rgba(56,189,248,0.14);
    border-color: rgba(56,189,248,0.65);
  }
  .item-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }
  .item-sub {
    color: var(--muted);
    font-size: 11px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .pill {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
  }
  .c-grooming { background: rgba(34,197,94,0.18); color: #4ade80; }
  .c-rear_climb { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .c-static { background: rgba(96,165,250,0.2); color: #93c5fd; }
  .c-other { background: rgba(167,139,250,0.2); color: #c4b5fd; }
  .c-discard { background: rgba(239,68,68,0.2); color: #f87171; }
  .c-pending { background: rgba(148,163,184,0.15); color: #94a3b8; }

  main {
    display: flex;
    flex-direction: column;
    padding: 10px 14px;
    gap: 10px;
    min-height: 0;
    overflow-y: auto;
  }
  .info-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
    font-size: 13px;
  }
  .info-left { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .vs-box {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    padding: 3px 9px;
    border-radius: 7px;
    font-weight: 700;
  }
  .video-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.9fr);
    gap: 10px;
    min-height: 360px;
    flex: 1;
  }
  .stage-card {
    background: #05080e;
    border: 1px solid var(--border);
    border-radius: 10px;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    min-height: 320px;
  }
  .stage-label {
    position: absolute;
    top: 8px;
    left: 10px;
    z-index: 5;
    font-size: 12px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 6px;
    background: rgba(11, 16, 24, 0.78);
    border: 1px solid rgba(255,255,255,0.12);
    pointer-events: none;
  }
  .stage-label.right { left: auto; right: 10px; }
  #videoEl {
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0.01;
    pointer-events: none;
  }
  canvas.view {
    max-width: 100%;
    max-height: 100%;
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }

  .controls-bar {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 8px 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
  }
  .transport {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  #scrubber { flex: 1; min-width: 180px; accent-color: var(--accent); cursor: pointer; }
  #timelineCanvas {
    width: 100%;
    height: 22px;
    border-radius: 5px;
    background: #0e1623;
    border: 1px solid var(--border);
    display: block;
    cursor: pointer;
  }
  .probs-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }
  .prob-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 9px;
    font-size: 12px;
  }
  .prob-card.is-orig { border-color: rgba(248,113,113,0.6); }
  .prob-card.is-pred { border-color: rgba(56,189,248,0.8); box-shadow: inset 0 0 0 1px rgba(56,189,248,0.25); }
  .prob-head { display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 4px; }
  .prob-bar { height: 6px; background: #1c283b; border-radius: 99px; overflow: hidden; margin-bottom: 4px; }
  .prob-bar > span { display: block; height: 100%; }
  .prob-sub { color: var(--muted); font-size: 11px; }

  .decision-panel {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 10px 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
  }
  .decision-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .btn-dec {
    font-weight: 700;
    padding: 9px 13px;
    font-size: 13px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .kbd {
    font-size: 11px;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(0,0,0,0.35);
    border: 1px solid rgba(255,255,255,0.22);
    font-family: ui-monospace, Consolas, monospace;
  }
  .btn-g { border-color: rgba(34,197,94,0.6); background: rgba(34,197,94,0.14); }
  .btn-g:hover { background: rgba(34,197,94,0.26); }
  .btn-r { border-color: rgba(245,158,11,0.6); background: rgba(245,158,11,0.14); }
  .btn-r:hover { background: rgba(245,158,11,0.26); }
  .btn-s { border-color: rgba(96,165,250,0.6); background: rgba(96,165,250,0.14); }
  .btn-s:hover { background: rgba(96,165,250,0.26); }
  .btn-o { border-color: rgba(167,139,250,0.6); background: rgba(167,139,250,0.14); }
  .btn-o:hover { background: rgba(167,139,250,0.26); }
  .btn-d { border-color: rgba(239,68,68,0.6); background: rgba(239,68,68,0.14); }
  .btn-d:hover { background: rgba(239,68,68,0.26); }
  .btn-keep { border-color: #64748b; }
  .btn-accept { border-color: #38bdf8; background: rgba(56,189,248,0.18); }
  .btn-dec.selected { box-shadow: 0 0 0 2px #fff; }

  .note-row {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 12px;
    color: var(--muted);
  }
  #noteInput {
    flex: 1;
    min-width: 220px;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 12px;
  }
  label.chk { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; }
  .toast {
    position: fixed;
    right: 16px;
    bottom: 16px;
    background: #102a22;
    border: 1px solid #10b981;
    color: #a7f3d0;
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s;
    z-index: 40;
  }
  .toast.show { opacity: 1; }
  dialog {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 12px;
    max-width: 560px;
    width: 92vw;
    padding: 18px 20px;
  }
  dialog::backdrop { background: rgba(0,0,0,0.65); }
  .shortcut-grid {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 6px 14px;
    font-size: 13px;
    margin: 12px 0;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>V5 纯个体错题复核台</span>
    <span class="badge" id="hdrSummary">加载中…</span>
    <span class="badge ok" id="hdrSave">自动保存就绪</span>
  </div>
  <div class="progress-wrap">
    <div class="progress-bar"><div class="progress-fill" id="progFill"></div></div>
    <span class="badge" id="progText">0 / 0</span>
  </div>
  <div class="header-actions">
    <button type="button" id="btnNextUnrev" title="跳转到下一条未复核 (N)">下一未审 <span class="kbd">N</span></button>
    <button type="button" id="btnUndo" title="撤销上一次决定 (Z)">撤销 <span class="kbd">Z</span></button>
    <button type="button" id="btnExport">导出 JSON</button>
    <button type="button" id="btnHelp">快捷键 <span class="kbd">?</span></button>
  </div>
</header>

<div class="layout">
  <aside>
    <div class="filters">
      <div class="filter-row">
        <select id="fltStatus" aria-label="按复核状态筛选">
          <option value="all">状态：全部</option>
          <option value="pending">仅看：未复核</option>
          <option value="done">仅看：已复核</option>
          <option value="changed">仅看：已改标/剔除</option>
        </select>
        <select id="fltDataset" aria-label="按来源数据集筛选">
          <option value="all">数据集：全部</option>
        </select>
      </div>
      <select id="fltGroup" aria-label="按优先级分组筛选">
        <option value="all">优先级分组：全部</option>
        <option value="pure_grs">★ 核心纯个体 G↔R↔S 冲突（优先审）</option>
        <option value="grs_to_other">个体→Other（核查是否真社交/移动）</option>
      </select>
      <select id="fltPair" aria-label="按混淆类型筛选">
        <option value="all">混淆类型：全部</option>
      </select>
      <select id="fltSession" aria-label="按录像会话筛选">
        <option value="all">录像会话：全部</option>
      </select>
    </div>
    <div class="list" id="clipList" role="listbox" aria-label="复核片段列表"></div>
  </aside>

  <main>
    <div class="info-strip">
      <div class="info-left">
        <strong id="clipTitle">#1</strong>
        <span class="pill" id="groupPill"></span>
        <span class="vs-box" id="vsBox">原标 → 模型预测</span>
        <span class="badge" id="metaBadge"></span>
        <span class="badge" id="tagBadge"></span>
      </div>
      <div id="curDecisionBadge"></div>
    </div>

    <div class="video-grid">
      <div class="stage-card">
        <div class="stage-label" id="fullLabel">全笼视角（绿框=目标鼠 / 橙虚线=互动鼠）</div>
        <div class="stage-label right" id="frameLabel">帧 0 / 0</div>
        <video id="videoEl" playsinline muted loop preload="auto" crossorigin="anonymous"></video>
        <canvas class="view" id="fullCanvas"></canvas>
      </div>
      <div class="stage-card">
        <div class="stage-label" id="zoomLabel">目标鼠 3.2× 局部放大（保留笼壁）</div>
        <canvas class="view" id="zoomCanvas"></canvas>
      </div>
    </div>

    <div class="controls-bar">
      <div class="transport">
        <button type="button" id="btnPlay">暂停 <span class="kbd">Space</span></button>
        <button type="button" id="btnPrevFrame" title="上一帧 (←)">◀ 帧</button>
        <button type="button" id="btnNextFrame" title="下一帧 (→)">帧 ▶</button>
        <button type="button" id="btnReplay" title="重播 (R)">重播 <span class="kbd">R</span></button>
        <button type="button" id="btnSpeed" title="切换倍速 (Q)">1.0×</button>
        <button type="button" id="btnOverlay" title="开关框和关键点 (B)">框+骨架: 开</button>
        <input type="range" id="scrubber" min="0" max="100" step="1" value="0" aria-label="视频帧进度条" />
        <button type="button" id="btnPrevClip" title="上一条 (P)">上一条 <span class="kbd">P</span></button>
        <button type="button" id="btnNextClip" title="下一条 (J)">下一条 <span class="kbd">J</span></button>
      </div>
      <canvas id="timelineCanvas" height="22" title="逐帧融合概率条（绿=理毛 橙=站立 蓝=静止 紫=其他；点击跳转）"></canvas>
    </div>

    <div class="probs-grid" id="probsGrid"></div>

    <div class="decision-panel">
      <div class="decision-row">
        <button type="button" class="btn-dec btn-g" data-act="grooming"><span class="kbd">1</span> 理毛 Grooming</button>
        <button type="button" class="btn-dec btn-r" data-act="rear_climb"><span class="kbd">2</span> 站立/爬墙 Rearing</button>
        <button type="button" class="btn-dec btn-s" data-act="static"><span class="kbd">3</span> 静止 Static</button>
        <button type="button" class="btn-dec btn-o" data-act="other"><span class="kbd">4</span> 其他/移动/社交</button>
        <button type="button" class="btn-dec btn-d" data-act="discard"><span class="kbd">5</span> 边界模糊/剔除</button>
        <button type="button" class="btn-dec btn-keep" data-act="keep_original"><span class="kbd">K</span> 维持原标</button>
        <button type="button" class="btn-dec btn-accept" data-act="accept_model"><span class="kbd">A</span> 采纳模型预测</button>
      </div>
      <div class="note-row">
        <label class="chk"><input type="checkbox" id="chkAutoNext" checked /> 标注后自动跳到下一条未复核</label>
        <label class="chk"><input type="checkbox" id="chkShowKps" checked /> 显示7关键点</label>
        <input type="text" id="noteInput" placeholder="可选备注（回车保存当前备注，不触发快捷键）" />
      </div>
    </div>
  </main>
</div>

<div class="toast" id="toast" role="status" aria-live="polite"></div>

<dialog id="helpDialog">
  <h3 style="margin:0 0 8px 0;">快捷键说明</h3>
  <div class="shortcut-grid">
    <span class="kbd">1 / 2 / 3 / 4</span><span>直接改判为：理毛 / 站立爬墙 / 静止 / 其他</span>
    <span class="kbd">5</span><span>标记为「边界模糊/截断/建议剔除」</span>
    <span class="kbd">K</span><span>维持原始标签（模型误判，原标正确）</span>
    <span class="kbd">A</span><span>一键采纳 V5 模型预测标签</span>
    <span class="kbd">Space</span><span>播放 / 暂停</span>
    <span class="kbd">← / →</span><span>逐帧后退 / 前进（自动暂停细看）</span>
    <span class="kbd">R / Q</span><span>从头重播 / 切换播放倍速（0.5× / 1× / 1.5× / 0.25×）</span>
    <span class="kbd">B</span><span>开关目标鼠绿框与关键点叠加</span>
    <span class="kbd">N / P / J</span><span>下一条未复核 / 上一条 / 下一条</span>
    <span class="kbd">Z</span><span>撤销刚才那次标注并跳回该条</span>
  </div>
  <p style="font-size:12px;color:var(--muted);margin:6px 0 12px 0;">
    所有决定实时原子保存到本地 <code>reviews/v5_audit_206/decisions.json</code>，绝不修改原始 <code>F:\总数据集</code> 或 <code>F:\二次启发式数据集</code>。
  </p>
  <button type="button" id="btnCloseHelp">知道了</button>
</dialog>

<script>
(() => {
  const NAMES_ZH = {
    grooming: "理毛",
    rear_climb: "站立/爬墙",
    static: "静止",
    other: "其他",
    discard: "模糊/剔除",
  };
  const COLORS = {
    grooming: "#22c55e",
    rear_climb: "#f59e0b",
    static: "#60a5fa",
    other: "#a78bfa",
  };
  const CLASSES = ["grooming", "rear_climb", "static", "other"];
  const SPEEDS = [1.0, 0.5, 0.25, 1.5];

  let queueData = null;
  let items = [];
  let filtered = [];
  let decisions = {};
  let undoStack = [];
  let curIdx = 1;
  let curOverlay = null;
  let overlayCache = new Map();
  let speedPos = 0;
  let showOverlay = true;
  let rafId = 0;

  const videoEl = document.getElementById("videoEl");
  const fullCanvas = document.getElementById("fullCanvas");
  const zoomCanvas = document.getElementById("zoomCanvas");
  const fullCtx = fullCanvas.getContext("2d");
  const zoomCtx = zoomCanvas.getContext("2d");
  const timelineCanvas = document.getElementById("timelineCanvas");
  const tlCtx = timelineCanvas.getContext("2d");

  const scrubber = document.getElementById("scrubber");
  const clipList = document.getElementById("clipList");
  const noteInput = document.getElementById("noteInput");
  const toastEl = document.getElementById("toast");
  const helpDialog = document.getElementById("helpDialog");

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => toastEl.classList.remove("show"), 1600);
  }

  function itemByIdx(idx) {
    return items.find(it => it.idx === idx) || items[0];
  }

  function effectiveLabel(it, dec) {
    if (!dec) return null;
    return dec.final_label;
  }

  function updateProgress() {
    const total = items.length;
    const done = items.filter(it => Boolean(decisions[it.sample_uid])).length;
    const changed = items.filter(it => {
      const d = decisions[it.sample_uid];
      return d && (d.final_label === "discard" || d.final_label !== it.orig_4way_name);
    }).length;
    const pct = total ? (done / total) * 100 : 0;
    document.getElementById("progFill").style.width = pct.toFixed(1) + "%";
    document.getElementById("progText").textContent = `${done} / ${total}（改标/剔除 ${changed}）`;
    const exSoc = queueData.excluded_social_total || 0;
    const nGrs = (queueData.by_group && queueData.by_group.pure_grs) || 0;
    document.getElementById("hdrSummary").textContent =
      `纯个体 ${total} 段（核心 G↔R↔S ${nGrs} · 已移出社交 ${exSoc} 段）`;
  }

  function populateFilterOptions() {
    const fltDs = document.getElementById("fltDataset");
    for (const [ds, cnt] of Object.entries(queueData.by_dataset || {})) {
      const opt = document.createElement("option");
      opt.value = ds;
      opt.textContent = `${ds} (${cnt})`;
      fltDs.appendChild(opt);
    }
    const fltGrp = document.getElementById("fltGroup");
    const bg = queueData.by_group || {};
    fltGrp.options[0].textContent = `优先级分组：全部 (${items.length})`;
    fltGrp.options[1].textContent = `★ 核心纯个体 G↔R↔S (${bg.pure_grs || 0}，排前优先审)`;
    fltGrp.options[2].textContent = `个体→Other (${bg.grs_to_other || 0}，查社交/移动)`;
    const fltPair = document.getElementById("fltPair");
    for (const [k, cnt] of Object.entries(queueData.by_pair || {})) {
      const [a, b] = k.split("->");
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = `${NAMES_ZH[a] || a} → ${NAMES_ZH[b] || b} (${cnt})`;
      fltPair.appendChild(opt);
    }
    const fltSess = document.getElementById("fltSession");
    for (const [s, cnt] of Object.entries(queueData.by_session || {})) {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = `[${cnt}] ${s}`;
      fltSess.appendChild(opt);
    }
  }

  function applyFilters() {
    const st = document.getElementById("fltStatus").value;
    const ds = document.getElementById("fltDataset").value;
    const grp = document.getElementById("fltGroup").value;
    const pr = document.getElementById("fltPair").value;
    const ss = document.getElementById("fltSession").value;
    filtered = items.filter(it => {
      const dec = decisions[it.sample_uid];
      if (st === "pending" && dec) return false;
      if (st === "done" && !dec) return false;
      if (st === "changed" && (!dec || (dec.final_label === it.orig_4way_name && dec.final_label !== "discard"))) return false;
      if (ds !== "all" && it.dataset !== ds) return false;
      if (grp !== "all" && it.audit_group !== grp) return false;
      if (pr !== "all" && it.pair_key !== pr) return false;
      if (ss !== "all" && it.session_id !== ss) return false;
      return true;
    });
    renderList();
  }

  function renderList() {
    clipList.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (const it of filtered) {
      const dec = decisions[it.sample_uid];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "item-row" + (it.idx === curIdx ? " active" : "");
      btn.dataset.idx = String(it.idx);
      const pillCls = dec ? `c-${dec.final_label}` : "c-pending";
      const pillTxt = dec ? `✓ ${NAMES_ZH[dec.final_label]}` : "待审";
      btn.innerHTML = `
        <div class="item-top">
          <span><strong>#${it.idx}</strong> ${NAMES_ZH[it.orig_4way_name]} → <strong>${NAMES_ZH[it.pred_4way_name]}</strong> (${(it.fusion_conf*100).toFixed(0)}%)</span>
          <span class="pill ${pillCls}">${pillTxt}</span>
        </div>
        <div class="item-sub">${it.dataset} · ${it.lighting} · ${it.duration_s}s · ${it.session_id}</div>
      `;
      btn.addEventListener("click", () => loadClip(it.idx));
      frag.appendChild(btn);
    }
    clipList.appendChild(frag);
    const activeEl = clipList.querySelector(".item-row.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
  }

  function renderProbs(it) {
    const grid = document.getElementById("probsGrid");
    grid.innerHTML = "";
    CLASSES.forEach((cname, ci) => {
      const fp = it.fusion_probs[ci];
      const r1p = it.r1_probs[ci];
      const r2p = it.r2_probs[ci];
      const card = document.createElement("div");
      card.className = "prob-card" + (ci === it.orig_4way ? " is-orig" : "") + (ci === it.pred_4way ? " is-pred" : "");
      const mark = (ci === it.orig_4way ? " [原标]" : "") + (ci === it.pred_4way ? " [模型预测]" : "");
      card.innerHTML = `
        <div class="prob-head">
          <span style="color:${COLORS[cname]}">${NAMES_ZH[cname]}${mark}</span>
          <span>${(fp * 100).toFixed(1)}%</span>
        </div>
        <div class="prob-bar"><span style="width:${(fp*100).toFixed(1)}%;background:${COLORS[cname]}"></span></div>
        <div class="prob-sub">R1 多模态 ${(r1p*100).toFixed(1)}% · R2 纯视觉 ${(r2p*100).toFixed(1)}%</div>
      `;
      grid.appendChild(card);
    });
  }

  function renderDecisionState(it) {
    const dec = decisions[it.sample_uid];
    const badgeEl = document.getElementById("curDecisionBadge");
    if (dec) {
      badgeEl.innerHTML = `<span class="pill c-${dec.final_label}">已复核：${NAMES_ZH[dec.final_label]}（${dec.action}）</span>`;
      noteInput.value = dec.note || "";
    } else {
      badgeEl.innerHTML = `<span class="pill c-pending">未复核</span>`;
      noteInput.value = "";
    }
    document.querySelectorAll(".btn-dec").forEach(b => {
      const act = b.dataset.act;
      const isSel = dec && (dec.action === act || dec.final_label === act);
      b.classList.toggle("selected", Boolean(isSel));
    });
  }

  function drawTimeline(curFrame) {
    const w = timelineCanvas.clientWidth || 600;
    const h = 22;
    if (timelineCanvas.width !== w) timelineCanvas.width = w;
    tlCtx.clearRect(0, 0, w, h);
    if (!curOverlay || !curOverlay.timeline_probs || !curOverlay.timeline_probs.length) return;
    const tl = curOverlay.timeline_probs;
    const n = tl.length;
    const bw = w / n;
    for (let i = 0; i < n; i++) {
      const probs = tl[i];
      let yAcc = 0;
      for (let c = 0; c < 4; c++) {
        const segH = probs[c] * h;
        tlCtx.fillStyle = COLORS[CLASSES[c]];
        tlCtx.fillRect(i * bw, yAcc, Math.ceil(bw), segH);
        yAcc += segH;
      }
    }
    const fc = Math.max(1, curOverlay.frame_count - 1);
    const xPos = (curFrame / fc) * w;
    tlCtx.fillStyle = "#ffffff";
    tlCtx.fillRect(Math.max(0, xPos - 1), 0, 2, h);
  }

  function getNearestBox(boxes, fIdx) {
    if (!boxes || !boxes.length) return null;
    if (boxes[fIdx]) return boxes[fIdx];
    for (let d = 1; d <= 15; d++) {
      if (fIdx - d >= 0 && boxes[fIdx - d]) return boxes[fIdx - d];
      if (fIdx + d < boxes.length && boxes[fIdx + d]) return boxes[fIdx + d];
    }
    return null;
  }

  function renderFrame() {
    rafId = requestAnimationFrame(renderFrame);
    if (videoEl.readyState < 2 || !curOverlay) return;
    const vw = videoEl.videoWidth || curOverlay.width;
    const vh = videoEl.videoHeight || curOverlay.height;
    if (!vw || !vh) return;

    const fps = curOverlay.fps || 30.0;
    const fc = Math.max(1, curOverlay.frame_count);
    const fIdx = Math.max(0, Math.min(fc - 1, Math.round(videoEl.currentTime * fps)));
    scrubber.max = String(fc - 1);
    if (document.activeElement !== scrubber) scrubber.value = String(fIdx);
    document.getElementById("frameLabel").textContent = `帧 ${fIdx} / ${fc - 1} (${videoEl.currentTime.toFixed(2)}s)`;

    if (fullCanvas.width !== vw || fullCanvas.height !== vh) {
      fullCanvas.width = vw;
      fullCanvas.height = vh;
    }
    fullCtx.drawImage(videoEl, 0, 0, vw, vh);

    const tBox = curOverlay.target_boxes[fIdx];
    const tKps = curOverlay.target_kps[fIdx];
    const oBoxes = curOverlay.other_boxes[fIdx] || [];
    const showKps = document.getElementById("chkShowKps").checked;

    if (showOverlay) {
      // Secondary participant boxes (amber dashed)
      fullCtx.save();
      fullCtx.strokeStyle = "#f59e0b";
      fullCtx.lineWidth = Math.max(2, vw / 480);
      fullCtx.setLineDash([8, 5]);
      for (const ob of oBoxes) {
        const [oid, x1, y1, x2, y2] = ob;
        fullCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        fullCtx.fillStyle = "rgba(245,158,11,0.85)";
        fullCtx.font = `bold ${Math.max(14, Math.round(vw / 75))}px sans-serif`;
        fullCtx.fillText(`伙伴 #${oid}`, x1, Math.max(18, y1 - 5));
      }
      fullCtx.restore();

      // Primary target mouse box (bright emerald)
      if (tBox) {
        const [x1, y1, x2, y2] = tBox;
        fullCtx.save();
        fullCtx.strokeStyle = "#10b981";
        fullCtx.lineWidth = Math.max(3, vw / 360);
        fullCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const tag = `目标鼠 #${curOverlay.target_mouse_id}`;
        fullCtx.font = `bold ${Math.max(16, Math.round(vw / 64))}px sans-serif`;
        const tw = fullCtx.measureText(tag).width + 12;
        fullCtx.fillStyle = "rgba(16,185,129,0.92)";
        fullCtx.fillRect(x1, Math.max(0, y1 - 26), tw, 24);
        fullCtx.fillStyle = "#04130d";
        fullCtx.fillText(tag, x1 + 6, Math.max(18, y1 - 8));

        if (showKps && tKps && tKps.length === 7) {
          const edges = [[0,1],[0,2],[0,3],[3,4],[3,5],[3,6],[4,6],[5,6]];
          fullCtx.strokeStyle = "rgba(56,189,248,0.85)";
          fullCtx.lineWidth = Math.max(2, vw / 640);
          for (const [a, b] of edges) {
            if (tKps[a][2] > 0.2 && tKps[b][2] > 0.2) {
              fullCtx.beginPath();
              fullCtx.moveTo(tKps[a][0], tKps[a][1]);
              fullCtx.lineTo(tKps[b][0], tKps[b][1]);
              fullCtx.stroke();
            }
          }
          tKps.forEach((kp, ki) => {
            if (kp[2] <= 0.2) return;
            fullCtx.fillStyle = ki === 0 ? "#ef4444" : (ki === 6 ? "#facc15" : "#38bdf8");
            fullCtx.beginPath();
            fullCtx.arc(kp[0], kp[1], Math.max(3, vw / 360), 0, Math.PI * 2);
            fullCtx.fill();
          });
        }
        fullCtx.restore();
      }
    }

    // Zoomed 3.2x target-mouse canvas (keeping wall context visible)
    const ZSIZE = 440;
    if (zoomCanvas.width !== ZSIZE || zoomCanvas.height !== ZSIZE) {
      zoomCanvas.width = ZSIZE;
      zoomCanvas.height = ZSIZE;
    }
    zoomCtx.fillStyle = "#05080e";
    zoomCtx.fillRect(0, 0, ZSIZE, ZSIZE);
    const zBox = tBox || getNearestBox(curOverlay.target_boxes, fIdx);
    if (zBox) {
      const [x1, y1, x2, y2] = zBox;
      const cx = 0.5 * (x1 + x2);
      const cy = 0.5 * (y1 + y2);
      const side = Math.max(180, Math.max(x2 - x1, y2 - y1) * 3.2);
      const half = side * 0.5;
      const sx = Math.max(0, Math.min(vw - side, cx - half));
      const sy = Math.max(0, Math.min(vh - side, cy - half));
      const sw = Math.min(side, vw);
      const sh = Math.min(side, vh);
      zoomCtx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, ZSIZE, ZSIZE);
      if (showOverlay && tBox) {
        const scaleX = ZSIZE / sw;
        const scaleY = ZSIZE / sh;
        zoomCtx.strokeStyle = "rgba(16,185,129,0.85)";
        zoomCtx.lineWidth = 2;
        zoomCtx.strokeRect((x1 - sx) * scaleX, (y1 - sy) * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);
        if (showKps && tKps && tKps.length === 7) {
          tKps.forEach((kp, ki) => {
            if (kp[2] <= 0.2) return;
            zoomCtx.fillStyle = ki === 0 ? "#ef4444" : (ki === 6 ? "#facc15" : "#38bdf8");
            zoomCtx.beginPath();
            zoomCtx.arc((kp[0] - sx) * scaleX, (kp[1] - sy) * scaleY, 4, 0, Math.PI * 2);
            zoomCtx.fill();
          });
        }
      }
    } else {
      zoomCtx.drawImage(videoEl, 0, 0, vw, vh, 0, 0, ZSIZE, ZSIZE);
    }

    drawTimeline(fIdx);
  }

  async function loadClip(idx) {
    const it = itemByIdx(idx);
    if (!it) return;
    curIdx = it.idx;
    document.getElementById("clipTitle").textContent = `#${it.idx} / ${items.length}`;
    const gp = document.getElementById("groupPill");
    if (it.audit_group === "pure_grs") {
      gp.className = "pill c-grooming";
      gp.textContent = "★ 核心纯个体 G↔R↔S";
    } else {
      gp.className = "pill c-other";
      gp.textContent = "个体→Other（真社交/移动按4，纯个体按K）";
    }
    document.getElementById("vsBox").innerHTML =
      `原标 <span class="pill c-${it.orig_4way_name}">${NAMES_ZH[it.orig_4way_name]} (${it.orig_behavior})</span> ` +
      `→ 模型 <span class="pill c-${it.pred_4way_name}">${NAMES_ZH[it.pred_4way_name]} ${(it.fusion_conf*100).toFixed(1)}%</span>`;
    document.getElementById("metaBadge").textContent =
      `${it.dataset} · Fold ${it.v5_fold} · ${it.lighting} · ${it.duration_s}s (${it.frame_count}帧) · 目标鼠 #${it.target_mouse_id} · ${it.r1_r2_agree ? "双路一致" : "双路分歧"}`;
    document.getElementById("tagBadge").textContent = it.tags.length ? `标签: ${it.tags.join(", ")}` : it.session_id;
    renderProbs(it);
    renderDecisionState(it);
    renderList();

    if (overlayCache.has(it.idx)) {
      curOverlay = overlayCache.get(it.idx);
    } else {
      curOverlay = null;
      const resp = await fetch(`/api/tracks/${it.idx}`);
      curOverlay = await resp.json();
      overlayCache.set(it.idx, curOverlay);
    }

    videoEl.src = `/api/video/${it.idx}`;
    videoEl.playbackRate = SPEEDS[speedPos];
    videoEl.currentTime = 0;
    try { await videoEl.play(); } catch (_) {}
    document.getElementById("btnPlay").innerHTML = '暂停 <span class="kbd">Space</span>';
  }

  async function saveDecision(action) {
    const it = itemByIdx(curIdx);
    if (!it) return;
    let finalLabel = action;
    if (action === "keep_original") finalLabel = it.orig_4way_name;
    if (action === "accept_model") finalLabel = it.pred_4way_name;

    const prevDec = decisions[it.sample_uid] ? { ...decisions[it.sample_uid] } : null;
    undoStack.push({ idx: it.idx, sample_uid: it.sample_uid, prev: prevDec });

    const payload = {
      idx: it.idx,
      sample_uid: it.sample_uid,
      roi_key: it.roi_key,
      dataset: it.dataset,
      session_id: it.session_id,
      clip_id: it.clip_id,
      orig_behavior: it.orig_behavior,
      orig_4way_name: it.orig_4way_name,
      pred_4way_name: it.pred_4way_name,
      action,
      final_label: finalLabel,
      note: noteInput.value.trim(),
    };
    const resp = await fetch("/api/decisions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      showToast("保存失败！请检查本地服务");
      return;
    }
    const saved = await resp.json();
    decisions[it.sample_uid] = saved.record;
    document.getElementById("hdrSave").textContent = `已保存 ${saved.total_reviewed}/${items.length}`;
    updateProgress();
    renderDecisionState(it);
    showToast(`#${it.idx} → ${NAMES_ZH[finalLabel]}（已保存）`);

    if (document.getElementById("chkAutoNext").checked) {
      goNextUnreviewed(it.idx);
    } else {
      applyFilters();
    }
  }

  function goNextUnreviewed(afterIdx) {
    applyFilters();
    const pool = filtered.length ? filtered : items;
    const next1 = pool.find(x => x.idx > afterIdx && !decisions[x.sample_uid]);
    const next2 = next1 || pool.find(x => !decisions[x.sample_uid]);
    if (next2) {
      loadClip(next2.idx);
    } else {
      showToast("当前筛选列表已全部复核完成！");
    }
  }

  function stepClip(delta) {
    const pool = filtered.length ? filtered : items;
    const pos = pool.findIndex(x => x.idx === curIdx);
    if (pos < 0) return loadClip(pool[0].idx);
    const nPos = Math.max(0, Math.min(pool.length - 1, pos + delta));
    loadClip(pool[nPos].idx);
  }

  async function undoLast() {
    const last = undoStack.pop();
    if (!last) { showToast("没有可撤销的记录"); return; }
    if (last.prev) {
      await fetch("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(last.prev),
      });
      decisions[last.sample_uid] = last.prev;
    } else {
      await fetch(`/api/decisions/${encodeURIComponent(last.sample_uid)}`, { method: "DELETE" });
      delete decisions[last.sample_uid];
    }
    updateProgress();
    applyFilters();
    await loadClip(last.idx);
    showToast(`已撤销 #${last.idx}`);
  }

  function togglePlay() {
    if (videoEl.paused) {
      videoEl.play().catch(() => {});
      document.getElementById("btnPlay").innerHTML = '暂停 <span class="kbd">Space</span>';
    } else {
      videoEl.pause();
      document.getElementById("btnPlay").innerHTML = '播放 <span class="kbd">Space</span>';
    }
  }

  function stepFrame(delta) {
    if (!curOverlay) return;
    videoEl.pause();
    document.getElementById("btnPlay").innerHTML = '播放 <span class="kbd">Space</span>';
    const fps = curOverlay.fps || 30.0;
    const fc = Math.max(1, curOverlay.frame_count);
    const curF = Math.round(videoEl.currentTime * fps);
    const nextF = Math.max(0, Math.min(fc - 1, curF + delta));
    videoEl.currentTime = nextF / fps;
  }

  // Event bindings
  document.querySelectorAll(".btn-dec").forEach(btn => {
    btn.addEventListener("click", () => saveDecision(btn.dataset.act));
  });
  document.getElementById("btnPlay").addEventListener("click", togglePlay);
  document.getElementById("btnPrevFrame").addEventListener("click", () => stepFrame(-1));
  document.getElementById("btnNextFrame").addEventListener("click", () => stepFrame(1));
  document.getElementById("btnReplay").addEventListener("click", () => { videoEl.currentTime = 0; videoEl.play().catch(() => {}); });
  document.getElementById("btnSpeed").addEventListener("click", () => {
    speedPos = (speedPos + 1) % SPEEDS.length;
    videoEl.playbackRate = SPEEDS[speedPos];
    document.getElementById("btnSpeed").textContent = SPEEDS[speedPos].toFixed(2).replace(/\.00$/, ".0") + "×";
  });
  document.getElementById("btnOverlay").addEventListener("click", () => {
    showOverlay = !showOverlay;
    document.getElementById("btnOverlay").textContent = `框+骨架: ${showOverlay ? "开" : "关"}`;
  });
  document.getElementById("btnPrevClip").addEventListener("click", () => stepClip(-1));
  document.getElementById("btnNextClip").addEventListener("click", () => stepClip(1));
  document.getElementById("btnNextUnrev").addEventListener("click", () => goNextUnreviewed(curIdx));
  document.getElementById("btnUndo").addEventListener("click", undoLast);
  document.getElementById("btnExport").addEventListener("click", () => {
    window.location.href = "/api/export_decisions";
  });
  document.getElementById("btnHelp").addEventListener("click", () => helpDialog.showModal());
  document.getElementById("btnCloseHelp").addEventListener("click", () => helpDialog.close());
  helpDialog.addEventListener("click", (e) => { if (e.target === helpDialog) helpDialog.close(); });

  ["fltStatus", "fltDataset", "fltGroup", "fltPair", "fltSession"].forEach(id => {
    document.getElementById(id).addEventListener("change", applyFilters);
  });

  scrubber.addEventListener("input", () => {
    if (!curOverlay) return;
    videoEl.currentTime = Number(scrubber.value) / (curOverlay.fps || 30.0);
  });
  timelineCanvas.addEventListener("click", (e) => {
    if (!curOverlay) return;
    const rect = timelineCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    videoEl.currentTime = (frac * (curOverlay.frame_count - 1)) / (curOverlay.fps || 30.0);
  });
  noteInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const it = itemByIdx(curIdx);
      const dec = decisions[it.sample_uid];
      if (dec) saveDecision(dec.action);
      noteInput.blur();
    }
  });

  window.addEventListener("keydown", (e) => {
    if (document.activeElement === noteInput || document.activeElement.tagName === "SELECT") return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "1") { e.preventDefault(); saveDecision("grooming"); }
    else if (k === "2") { e.preventDefault(); saveDecision("rear_climb"); }
    else if (k === "3") { e.preventDefault(); saveDecision("static"); }
    else if (k === "4") { e.preventDefault(); saveDecision("other"); }
    else if (k === "5") { e.preventDefault(); saveDecision("discard"); }
    else if (k === "k") { e.preventDefault(); saveDecision("keep_original"); }
    else if (k === "a") { e.preventDefault(); saveDecision("accept_model"); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); stepFrame(-1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); stepFrame(1); }
    else if (k === "r") { e.preventDefault(); videoEl.currentTime = 0; videoEl.play().catch(() => {}); }
    else if (k === "q") { e.preventDefault(); document.getElementById("btnSpeed").click(); }
    else if (k === "b") { e.preventDefault(); document.getElementById("btnOverlay").click(); }
    else if (k === "n") { e.preventDefault(); goNextUnreviewed(curIdx); }
    else if (k === "p") { e.preventDefault(); stepClip(-1); }
    else if (k === "j") { e.preventDefault(); stepClip(1); }
    else if (k === "z") { e.preventDefault(); undoLast(); }
    else if (e.key === "?") { e.preventDefault(); helpDialog.showModal(); }
  });

  async function init() {
    const [qResp, dResp] = await Promise.all([fetch("/api/queue"), fetch("/api/decisions")]);
    queueData = await qResp.json();
    items = queueData.items || [];
    const dJson = await dResp.json();
    decisions = dJson.decisions || {};
    populateFilterOptions();
    updateProgress();
    applyFilters();
    const firstUnrev = items.find(it => !decisions[it.sample_uid]) || items[0];
    if (firstUnrev) await loadClip(firstUnrev.idx);
    rafId = requestAnimationFrame(renderFrame);
  }
  init();
})();
</script>
</body>
</html>
"""


class ReviewState:
    def __init__(self, review_dir: Path) -> None:
        self.review_dir = review_dir.resolve()
        self.queue_path = self.review_dir / "audit_queue.json"
        self.tracks_dir = self.review_dir / "tracks_overlay"
        self.decisions_path = self.review_dir / "decisions.json"
        self.history_path = self.review_dir / "history.jsonl"
        self.lock = threading.Lock()

        if not self.queue_path.is_file():
            raise FileNotFoundError(f"Missing audit_queue.json in {self.review_dir}")
        self.queue = json.loads(self.queue_path.read_text(encoding="utf-8"))
        self.by_idx: dict[int, dict[str, Any]] = {int(it["idx"]): it for it in self.queue["items"]}
        self.by_uid: dict[str, dict[str, Any]] = {str(it["sample_uid"]): it for it in self.queue["items"]}

        if self.decisions_path.is_file():
            raw = json.loads(self.decisions_path.read_text(encoding="utf-8"))
            self.decisions: dict[str, dict[str, Any]] = dict(raw.get("decisions", {}))
        else:
            self.decisions = {}

    def _persist_locked(self) -> None:
        summary_counts: dict[str, int] = {}
        changed_count = 0
        discard_count = 0
        keep_count = 0
        for uid, rec in self.decisions.items():
            fl = rec["final_label"]
            summary_counts[fl] = summary_counts.get(fl, 0) + 1
            if fl == "discard":
                discard_count += 1
            elif fl == rec.get("orig_4way_name"):
                keep_count += 1
            else:
                changed_count += 1

        payload = {
            "schema_version": "v5_audit_decisions_v1",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_items": len(self.by_idx),
            "total_reviewed": len(self.decisions),
            "keep_original_count": keep_count,
            "relabeled_count": changed_count,
            "discard_count": discard_count,
            "by_final_label": summary_counts,
            "decisions": self.decisions,
        }
        tmp = self.decisions_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.decisions_path)

    def save_decision(self, data: dict[str, Any]) -> dict[str, Any]:
        uid = str(data.get("sample_uid", ""))
        if uid not in self.by_uid:
            raise KeyError(f"Unknown sample_uid: {uid}")
        action = str(data.get("action", ""))
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action: {action}")
        it = self.by_uid[uid]
        final_label = str(data.get("final_label", ""))
        if final_label not in ("grooming", "rear_climb", "static", "other", "discard"):
            if action == "keep_original":
                final_label = it["orig_4way_name"]
            elif action == "accept_model":
                final_label = it["pred_4way_name"]
            else:
                final_label = action

        rec = {
            "idx": int(it["idx"]),
            "sample_uid": uid,
            "roi_key": it["roi_key"],
            "dataset": it["dataset"],
            "session_id": it["session_id"],
            "clip_id": it["clip_id"],
            "orig_behavior": it["orig_behavior"],
            "orig_4way_name": it["orig_4way_name"],
            "pred_4way_name": it["pred_4way_name"],
            "action": action,
            "final_label": final_label,
            "final_4way": LABEL_TO_4WAY.get(final_label, -1),
            "note": str(data.get("note", "")).strip(),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.lock:
            self.decisions[uid] = rec
            self._persist_locked()
            with self.history_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_rev = len(self.decisions)
        return {"ok": True, "record": rec, "total_reviewed": total_rev}

    def delete_decision(self, uid: str) -> dict[str, Any]:
        with self.lock:
            existed = self.decisions.pop(uid, None) is not None
            self._persist_locked()
            with self.history_path.open("a", encoding="utf-8") as hf:
                hf.write(
                    json.dumps(
                        {"event": "undo_delete", "sample_uid": uid, "saved_at": datetime.now(timezone.utc).isoformat()},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            total_rev = len(self.decisions)
        return {"ok": True, "deleted": existed, "total_reviewed": total_rev}


def _make_handler(state: ReviewState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200, *, download_name: str | None = None) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(body)

        def _serve_video_range(self, path: Path) -> None:
            size = path.stat().st_size
            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if range_hdr:
                m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(size - 1, int(m.group(2)))
                    if start >= size or start > end:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(262144, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            p = parsed.path
            if p in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if p == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "total_items": len(state.by_idx),
                        "total_reviewed": len(state.decisions),
                        "review_dir": str(state.review_dir),
                    }
                )
                return
            if p == "/api/queue":
                self._send_json(state.queue)
                return
            if p == "/api/decisions":
                with state.lock:
                    self._send_json({"total_reviewed": len(state.decisions), "decisions": state.decisions})
                return
            if p == "/api/export_decisions":
                with state.lock:
                    state._persist_locked()
                    payload = json.loads(state.decisions_path.read_text(encoding="utf-8"))
                self._send_json(payload, download_name="v5_audit_206_decisions.json")
                return
            m_tr = re.fullmatch(r"/api/tracks/(\d+)", p)
            if m_tr:
                idx = int(m_tr.group(1))
                tf = state.tracks_dir / f"{idx:03d}.json"
                if not tf.is_file():
                    self._send_json({"error": "track overlay not found"}, status=404)
                    return
                raw = tf.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            m_vid = re.fullmatch(r"/api/video/(\d+)", p)
            if m_vid:
                idx = int(m_vid.group(1))
                it = state.by_idx.get(idx)
                if not it:
                    self._send_json({"error": "clip not found"}, status=404)
                    return
                vpath = Path(it["clip_dir"]) / "clip.mp4"
                if not vpath.is_file():
                    self._send_json({"error": "clip.mp4 missing on disk"}, status=404)
                    return
                self._serve_video_range(vpath)
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/decisions":
                self._send_json({"error": "not found"}, status=404)
                return
            cl = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(cl)
            try:
                body = json.loads(raw.decode("utf-8"))
                res = state.save_decision(body)
                self._send_json(res, status=200)
            except (ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, status=400)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            m = re.match(r"^/api/decisions/(.+)$", parsed.path)
            if not m:
                self._send_json({"error": "not found"}, status=404)
                return
            from urllib.parse import unquote

            uid = unquote(m.group(1))
            res = state.delete_decision(uid)
            self._send_json(res, status=200)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    state = ReviewState(args.review_dir)
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
    print(
        f"V5 Audit Review Server listening on http://{args.host}:{args.port}/ "
        f"(items={len(state.by_idx)}, reviewed={len(state.decisions)}, dir={state.review_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
