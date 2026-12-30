# Group v3.1 群体行为识别基准评估与版本对比报告 (`v1 vs v2.2 vs v3 vs v3.1`)

> 类别名称严格使用数据集文件夹英文原名：`Social clustering`、`Huddling`、`Group locomotion`、`Dispersal`、`none`。

---

## 1. 数据清洗与方案 A + 方案 B 升级摘要

### 1.1 `< 3.0s` `Group locomotion` 数据清洗回执
- **清洗规则**：`Group locomotion` 要求持续时长 `>= 3.0s`。
- **移除样本**：`Group locomotion_WIN_20260919_19_28_18_Pro_part001_006203-006265`（`63 帧 @ 30.013 fps = 2.0991s`），已无损归档至 [cleaned_out_clips](file:///f:/deeplearn%20mouse/reports/cleaned_out_clips/group_locomotion_under_3s/Group%20locomotion_WIN_20260919_19_28_18_Pro_part001_006203-006265)（SHA-256 与字节数已校验）。
- **清洗后数据集规模**（详见 [gl_under3s_cleanup_receipt.json](file:///f:/deeplearn%20mouse/reports/gl_under3s_cleanup_receipt.json)）：
  - `F:\人工数据集`：`1520 -> 1519`（`Group locomotion: 11 -> 10`，最短 `>= 3.23s`）
  - `F:\启发式数据集`：`1649`（`Group locomotion: 11`，最短为 `90f @ 30.0fps = 3.0000s`，未修改）
  - `F:\总数据集`：`3169 -> 3168`（`Group locomotion: 22 -> 21`，15 个行为分区恒等与磁盘清单校验全通过）

### 1.2 方案 A（推理校准、低支撑阈值搜索与物理约束门控）
1. **消除 `prob / thr` 抢类偏置**：`PerBehaviorFusionModel.decode_5class` 与 `decode_video_group_events_v3` 改为仅在过阈值候选中按校准后概率排序，不再让低阈值小类以 `prob / thr` 反超更高置信度的 `Social clustering`。
2. **低支撑类精确率优先调参**：`PerBehaviorFusionModel.fit_from_oof` 对 OOF 正样本 `< 20` 的类别启用 `0.35 * F1 + 0.65 * F0.5` 目标、召回下限 `0.35`、阈值网格 `0.55..0.85` 与平坦区间上界择优（`Group locomotion` 阈值由 v3 的 `0.44` 提升至 `0.75`）。
3. **`Group locomotion` 视频物理门控 + 跨类去重**：收紧 `duration_s >= 3.0`、`sep_ratio <= 1.30`、`delta_sep_cm <= 4.0`、`min_speed_bl_s >= 0.50`、`path_straightness >= 0.55`，并增加跨类 `Dispersal` 子窗 NMS 与概率排序。

### 1.3 方案 B（干净缓存 + 70 个边界硬负样本 + Colab T4 云端重训）
- 重建 [cache_audit.json](file:///f:/deeplearn%20mouse/runs/group_v3_1/cache/cache_audit.json)：Train=`606`（`Social clustering: 23, Huddling: 88, Group locomotion: 10, Dispersal: 35, none: 450`），新增 `40` 个 `short_sync_under3s` 与 `30` 个 `short_dispersing_subwin` 硬负样本（总硬负样本 `290`）；SSL 无标注样本 `675`；External Val=`821`（`0` Session 重叠、`0` Clip 重叠、`0` 缺端点负样本）。
- 在 Google Colab T4（`torch 2.14.1+cu130`，耗时 `3880.6s`，未向云端发送任何 Val 数据）完成 4 折 OOF + 3 种子双分支集成训练，本地已缓存无版本告警的 `gbdt_v3.pkl` 并确认云端实例全部销毁（`0` 残留）。

---

## 2. 训练集 4-Fold OOF 对比 (`v3 n=537` vs `v3.1 n=606`)

| 模型 | 训练集样本 | Accuracy | Macro F1 (4 pos) | Macro PR-AUC (4 pos) | `Group locomotion` P / R / F1 |
|---|---:|---:|---:|---:|---:|
| `v3 per_behavior_fusion` | 537 | 0.9609 | 0.8243 | 0.8267 | 0.8750 / 0.6364 / 0.7368 (`n=11`) |
| `v3.1 st_hypergraph_v3` | 606 | 0.9158 | 0.6697 | 0.6770 | 0.3077 / 0.4000 / 0.3478 (`n=10`) |
| `v3.1 mstcn_hyperpool_v3` | 606 | 0.9323 | 0.6998 | 0.7170 | 0.3333 / 0.4000 / 0.3636 (`n=10`) |
| `v3.1 monotonic_physics_gbdt` | 606 | 0.9472 | 0.7323 | 0.7513 | 0.4000 / 0.4000 / 0.4000 (`n=10`) |
| `v3.1 per_behavior_fusion` | 606 | 0.9653 | 0.8027 | 0.7771 | 0.8000 / 0.4000 / 0.5333 (`n=10`) |
| `v3.1 per_behavior_fusion_gated` | 606 | 0.9670 | 0.8068 | 0.7771 | 0.8000 / 0.4000 / 0.5333 (`n=10`) |

---

## 3. 外部验证集子群分类对比 (`F:\启发式数据集`, `n=821`, 严格跨 Session 盲测)

### 3.1 总体指标 (`v1 vs v2.2 vs v3 vs v3.1`)

| 版本 / 模型 | Accuracy | Macro F1 (4 pos) | Macro PR-AUC (4 pos) | 备注 |
|---|---:|---:|---:|---|
| `v1 MSTCN` | 0.8928 | 0.8080 | 0.8835 | 早期基线 |
| `v2.2 MSTCN (cal)` | 0.7868 | 0.7190 | 0.8606 | 多尺子群基线 |
| `v3 per_behavior_fusion` | 0.9415 | 0.8841 | **0.9720** | `GL P=0.5556` 拉低 Macro F1 |
| `v3.1 st_hypergraph_v3` | 0.9525 | 0.8887 | 0.9232 | 单家族集成 |
| `v3.1 mstcn_hyperpool_v3` | 0.9415 | 0.8601 | 0.9004 | 单家族集成 |
| `v3.1 monotonic_physics_gbdt` | 0.9428 | 0.9074 | 0.9618 | 单调物理 GBDT 集成 |
| **`v3.1 per_behavior_fusion`** | **0.9586** | **0.9353** | 0.9595 | **方案 A+B 融合无硬门控（最优）** |
| `v3.1 per_behavior_fusion_gated` | 0.9537 | 0.9038 | 0.9595 | 叠加上下界硬门控 |

### 3.2 `v3.1 per_behavior_fusion` 各类精确率 / 召回率 / F1 对比

| 行为类别 | Support | `v2.2 (cal)` P / R / F1 | `v3` P / R / F1 | **`v3.1` P / R / F1** | `v3.1` PR-AUC |
|---|---:|---:|---:|---:|---:|
| `Social clustering` | 187 | 0.9806 / 0.5401 / 0.6966 | 1.0000 / 0.8663 / 0.9284 | **0.9942 / 0.9091 / 0.9497** | 0.9950 |
| `Huddling` | 39 | 0.9697 / 0.8205 / 0.8889 | 1.0000 / 0.8974 / 0.9459 | **1.0000 / 0.9231 / 0.9600** | 0.9527 |
| `Group locomotion` | 11 | 0.3750 / 0.5455 / 0.4444 | 0.5556 / 0.9091 / 0.6897 | **0.9000 / 0.8182 / 0.8571** | 0.8921 |
| `Dispersal` | 236 | 1.0000 / 0.7331 / 0.8460 | 0.9785 / 0.9661 / 0.9723 | **0.9828 / 0.9661 / 0.9744** | 0.9984 |
| `none` | 348 | — | 0.9062 / 0.9713 / 0.9376 | **0.9247 / 0.9885 / 0.9556** | 0.9948 |

> **关键观察**：在 `n=821` 外部验证集上，`v3.1 per_behavior_fusion` 实现了全部 4 个正类别 **Precision >= 0.9000、Recall >= 0.8182、Accuracy = 95.86%、Macro F1 = 0.9353**；其中 `Group locomotion` 精确率从 `v3` 的 `0.5556` 大幅提升至 `0.9000`（`+34.44pp`，仅 `1` 个假阳性），`F1` 从 `0.6897` 提升至 `0.8571`（`+16.74pp`）。而叠加固定下界规则的 `per_behavior_fusion_gated` 因将 2 条真实的重采样 `Group locomotion` 样本过滤为 `none`，使 `Group locomotion` 召回由 `0.8182` 降至 `0.6364`（`P=0.8750, F1=0.7368`）。

---

## 4. 全流程视频盲测评估对比 (`F:\启发式数据集`, 473 正片段 + 19 负片段)

### 4.1 整体端到端表现 (`Strict` 与 `Annotated-Focused`)

| 版本 / 模式 | Macro Prop Recall (J>=0.5) | Macro Event F1 | Micro Precision | Micro Recall | Micro F1 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| `v1 MSTCN Strict` | 0.9878 | 0.4336 | 0.3764 | 0.7146 | 0.4931 | 338 / 560 / 135 |
| `v2.2 MSTCN Strict` | 0.9685 | 0.4955 | 0.6453 | 0.5539 | 0.5961 | 262 / 144 / 211 |
| `v3 Strict (w/ ID recovery)` | 0.9717 | 0.6018 | 0.5732 | 0.7865 | 0.6631 | 372 / 277 / 101 |
| **`v3.1 Strict (w/ ID recovery)`** | 0.9717 | **0.6024** | **0.6029** | **0.7928** | **0.6849** | **375 / 247 / 98** |
| `v3.1 Strict (no ID recovery)` | 0.9717 | 0.5985 | 0.5789 | **0.8224** | 0.6795 | 389 / 283 / 84 |
| `v3.1 Raw (no rules)` | 0.9717 | 0.6099 | 0.6000 | 0.8055 | 0.6877 | 381 / 254 / 92 |
| `v2.2 MSTCN Focused` | — | 0.5898 | 0.8851 | 0.5539 | 0.6814 | — |
| `v3 Focused (w/ ID recovery)` | — | 0.7636 | 0.8435 | 0.7865 | 0.8140 | 372 / 69 / 101 |
| **`v3.1 Focused (w/ ID recovery)`** | — | **0.7741** | **0.8721** | **0.7928** | **0.8306** | **375 / 55 / 98** |
| `v3.1 Focused (no ID recovery)` | — | **0.7884** | **0.8922** | **0.8224** | **0.8559** | **389 / 47 / 84** |

- **误报分解 (`v3.1 Strict w/ ID recovery`, `FP=247`, 较 `v3 FP=277` 减少 30 个)**：`disjoint_background=192`（v3 为 208）、`wrong_cls_on_gt=19`（v3 为 32，降幅 `40.6%`）、`same_cls_dup=27`（v3 为 28）、`neg_clip_fp=9`（v3 为 9）；`recovered_id_events=109`；评估总耗时 `326.85s`。

### 4.2 视频盲测各类分项表现 (`v3` vs `v3.1`, w/ ID recovery)

| 行为类别 | 评估口径 | `v3` P / R / F1 (FP) | **`v3.1` P / R / F1 (FP)** | Mean Member Jaccard | Mean Boundary Err |
|---|---|---|---|---:|---:|
| `Social clustering` (`187`) | Strict / Focused | 0.5481 / 0.7914 / 0.6477 (`122`) / Foc P=0.8655 (`23`) | **0.6145 / 0.8182 / 0.7018 (`96`) / Foc P=0.9107 (`15`)** | 0.9578 | 0.031s |
| `Huddling` (`39`) | Strict / Focused | 0.5714 / 0.8205 / 0.6737 (`24`) / Foc P=0.8649 (`5`) | 0.5439 / 0.7949 / 0.6458 (`26`) / Foc P=0.8378 (`6`) | 0.8726 | 0.009s |
| `Group locomotion` (`11`) | Strict / Focused | 0.2667 / 0.7273 / 0.3902 (`22`) / Foc P=0.4706 (`9`) | **0.2727 / 0.5455 / 0.3636 (`16`) / Foc P=0.6667 (`3`)** | 0.9583 | 0.075s |
| `Dispersal` (`236`) | Strict / Focused | 0.6280 / 0.7797 / 0.6957 (`109`) / Foc P=0.8519 (`32`) | **0.6293 / 0.7839 / 0.6981 (`109`) / Foc P=0.8565 (`31`)** | 0.7710 | 0.324s |

### 4.3 盲测样本可视化与真实边界说明
- [Group_locomotion_clip-4339_000000-000133.json](file:///f:/deeplearn%20mouse/runs/group_v3_1/sample_predictions/Group_locomotion_clip-4339_000000-000133.json) & [叠加视频](file:///f:/deeplearn%20mouse/runs/group_v3_1/sample_predictions/Group_locomotion_clip-4339_000000-000133.mp4)：输出 `0 events`（`num_proposals=3`）。原因明确：`Group locomotion` 新阈值 `0.75` 与 `>=3.0s` / `min_speed_bl_s >= 0.50` / `path_straightness >= 0.55` / `delta_sep_cm <= 4.0` 在显著压低误报（Focused FP `9 -> 3`，`wrong_cls_on_gt` 总体 `32 -> 19`）的同时，对滑窗边界或中速齐走片段偏严格，导致视频端 `Group locomotion` 召回从 `8/11 (0.7273)` 降至 `6/11 (0.5455)`，Strict 下 `disjoint_background=13` 仍是下一阶段主矛盾（因启发式视频切块往往只在主片段级给出单一标注，未标注的背景同走片段会被 Strict 记为背景误报）。
- [Social_clustering_clip-1499_000000-000108.json](file:///f:/deeplearn%20mouse/runs/group_v3_1/sample_predictions/Social_clustering_clip-1499_000000-000108.json) & [叠加视频](file:///f:/deeplearn%20mouse/runs/group_v3_1/sample_predictions/Social_clustering_clip-1499_000000-000108.mp4)：精准命中 `mouse_ids=[3, 5, 6]`、`Social clustering`（`0.0s -> 3.6s`、`confidence=0.9857`、`delta_sep_cm=-28.02`、`path_straightness=0.957`）。

---

## 5. ONNX (opset 17) 数值一致性与部署实测

详见 [tensorrt_deploy_guide.json](file:///f:/deeplearn%20mouse/runs/group_v3_1/onnx/tensorrt_deploy_guide.json)：

| 模型 | ONNX 大小 | `max_abs_diff` | ORT CPU (bs=1 / 8 / 32) | PyTorch CPU (bs=1 / 8 / 32) | PyTorch CUDA FP16 (bs=1 / 8 / 32) |
|---|---:|---:|---:|---:|---:|
| `st_hypergraph_v3.onnx` | 1,407,607 B | `1.19e-07` | 3.343 / 18.097 / 61.101 ms | 25.878 / 53.771 / 82.709 ms | 20.166 / 22.997 / 20.158 ms |
| `mstcn_hyperpool_v3.onnx` | 967,469 B | `2.09e-07` | 1.593 / 6.319 / 12.500 ms | 9.831 / 27.926 / 23.163 ms | 15.026 / 13.641 / 13.476 ms |

- **RTX 3070 Ti / 3080 FP16 TensorRT 实时构建命令**：
  - `trtexec --onnx=runs/group_v3_1/onnx/st_hypergraph_v3.onnx --saveEngine=st_hypergraph_v3_fp16.engine --fp16 --minShapes=node_feats:1x3x20x24,edge_feats:1x3x3x20x15,hyper_feats:1x20x34,node_mask:1x3x20,time_mask:1x20,mouse_mask:1x3,duration_s:1 --optShapes=node_feats:8x4x70x24,edge_feats:8x4x4x70x15,hyper_feats:8x70x34,node_mask:8x4x70,time_mask:8x70,mouse_mask:8x4,duration_s:8 --maxShapes=node_feats:32x8x150x24,edge_feats:32x8x8x150x15,hyper_feats:32x150x34,node_mask:32x8x150,time_mask:32x150,mouse_mask:32x8,duration_s:32`
  - `trtexec --onnx=runs/group_v3_1/onnx/mstcn_hyperpool_v3.onnx --saveEngine=mstcn_hyperpool_v3_fp16.engine --fp16 --minShapes=node_feats:1x3x20x24,edge_feats:1x3x3x20x15,hyper_feats:1x20x34,node_mask:1x3x20,time_mask:1x20,mouse_mask:1x3,duration_s:1 --optShapes=node_feats:8x4x70x24,edge_feats:8x4x4x70x15,hyper_feats:8x70x34,node_mask:8x4x70,time_mask:8x70,mouse_mask:8x4,duration_s:8 --maxShapes=node_feats:32x8x150x24,edge_feats:32x8x8x150x15,hyper_feats:32x150x34,node_mask:32x8x150,time_mask:32x150,mouse_mask:32x8,duration_s:32`
- **A100 服务器离线批处理命令**：
  - `python scripts/predict_group_v3_video.py --model-dir runs/group_v3_1 --stats-json runs/group_v3_1/cache/train_physics_stats.json --device cuda --precision bf16 --compile --sample <clip_dir> --output pred.json`
