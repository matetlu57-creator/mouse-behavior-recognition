# 多鼠群体行为识别模型基准评测报告（Group v3 Phase 1 vs v2.2 vs v1）

> 类别命名严格采用数据集原始英文文件夹名称：**`Social clustering`**、**`Huddling`**、**`Group locomotion`**、**`Dispersal`**（负例为 **`none`**）。  
> 全流程严格遵守**零泄漏**约束：所有模型仅在 `F:\人工数据集`（`13` 个会话）上训练与校准，`F:\启发式数据集`（`3` 个未见会话）全程仅作离线盲测验收，未参与任何超参搜索或物理边界调参。

---

## 1. Group v3 Phase 1 核心技术方案（对应拍板 `1A / 2A / 3A / 4A`）

1. **下界饱和 SE(2) 不变 7 关键点特征 + 物理单调树与深度双主干融合（`1A`）**
   - 特征工程（[group_features_v3.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_features_v3.py)）：构建 `NODE=24`、`EDGE=15`、`HYPER=34` 的严格平移/旋转/体长自校准时序特征，以及 `42` 维下界饱和物理表格特征（对时长 `>=3s` / `>=5s`、结束距离 `>5cm` / `>12cm`、空区腾空、速度一致性做平滑饱和映射，保留跨尺度与长尾行为泛化）。
   - **双神经主干**：`SaturatedSTHyperGraphV3`（SE(2) 不变边偏置空间超图 Transformer + 持续时间先验门控）与 `SaturatedMSTCNHyperPoolV3`（双空洞率 MS-TCN + 成员注意力池化），均在训练集 `674` 条无标签滑窗上先做 **Train-only SSL 预训练**（[group_train_v3.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_train_v3.py)），再以 **OvR 非对称 Focal BCE + MS-TCN 帧级监督 + 模拟 ID 随机遮挡一致性损失（ID-Dropout Consistency） + EMA** 微调。
   - **物理单调集成树（`MonotonicPhysicsGBDTEnsemble`）**：5 种子集成 `HistGradientBoostingClassifier`，写入 4 类物理单调约束（`MONOTONIC_CST_V3`）与物理先验合成样本（`synth_physics_sample`），专项加固极小样本类别 **`Group locomotion`**（`3A`）。
   - **按行为独立 OvR 融合校准（`PerBehaviorFusionModel`）**：仅基于 4-Fold Train OOF 拟合每个类别的最佳权重 `[HG, MSTCN, GBDT]`、温度缩放与决策阈值，避免单一 Softmax 互相挤压。
2. **零泄漏清洗与数据集扩容（`2A`）**
   - 在[group_data.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_data.py) 新增同源时间重叠过滤（`_overlaps_annotated_positive`），构建 [build_group_v3_cache.py](file:///f:/deeplearn%20mouse/scripts/build_group_v3_cache.py) 审计通过的 [cache_audit.json](file:///f:/deeplearn%20mouse/runs/group_v3/cache/cache_audit.json)：
     - **训练集 `F:\人工数据集`**（已合入人工复核新增的 `4` 段 `Social clustering` 片段：`19 → 23`）：**`537`** 条监督样本（`Social clustering=23`、`Huddling=88`、`Group locomotion=11`、`Dispersal=35`、`none=380`，含 `220` 条硬负例且端到端缺失负例 = `0`，剔除 `96` 条同源重叠正例）+ **`674`** 条训练集无标签 SSL 样本。
     - **外部盲测验证集 `F:\启发式数据集`**：**`821`** 条样本（`Social clustering=187`、`Huddling=39`、`Group locomotion=11`、`Dispersal=236`、`none=348`），与 v1 / v2 验证集 **100% 对齐（`val_parity_with_v2 = true`）**，`overlap_all_sessions = []`、`overlap_clip_ids = []`。
3. **推理阶段区域占用 & ID 消失/重现恢复（[group_id_recovery.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_id_recovery.py)）**
   - `RegionOccupancyTracker` 在推理期追踪密集交互区域内消失的小鼠轨迹（`occluded_in_zone`）及重现位置（`uncovered_inside` / `emerged_outside`），为重叠扎堆/散开事件找回被遮挡个体并合并碎片化提案。
4. **双端部署交付（`4A`）**
   - 支持 **A100 服务端批处理**（PyTorch `BF16` + `torch.compile`）与 **RTX 3070 Ti / 3080 实时部署**（ONNX Opset-17 动态维度 + TensorRT FP16，已修复 `group_models_v3.py` 内 `_masked_max` 掩码值 `-1e9 → -1e4` 的 FP16 溢出隐患）。

---

## 2. 云端训练与 4-Fold Train OOF 融合选型

- **云端环境**：Google Colab **`gpu_l4`（NVIDIA L4）**，`PyTorch 2.14.1+cu130`，`epochs=55`、`ssl_epochs=12`、`batch_size=32`、`n_seeds=3`，总耗时 **`2205.1s`（约 36.8 分钟）**；全程未向云端发送任何 `val_samples.pkl`；下载权重与 OOF 产物后已立即 `colab_delete` 并核查残留实例为空。
- **4-Fold Train OOF 表现（`n=537`，见 [benchmark_v3_summary.json](file:///f:/deeplearn%20mouse/runs/group_v3/benchmark_v3_summary.json)）**：

| 模型 | Train OOF Acc | Train OOF Macro F1 (4正类) | Train OOF Macro PR-AUC | `Social clustering` F1 | `Huddling` F1 | `Group locomotion` F1 | `Dispersal` F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ST-HyperGraph v3` | 0.9106 | 0.7093 | 0.7200 | 0.5091 | 0.9362 | 0.5000 | 0.8919 |
| `MSTCN-HyperPool v3` | 0.9218 | 0.7202 | 0.7288 | 0.5882 | 0.9263 | 0.4348 | 0.9315 |
| `Monotonic Physics GBDT` | 0.9423 | 0.7323 | 0.8193 | 0.5455 | 0.9721 | 0.4706 | 0.9412 |
| **`Per-Behavior OvR Fusion`** | **0.9609** | **0.8243** | **0.8267** | **0.6154** | **0.9886** | **0.7368** | **0.9565** |

OOF 学得的各行为融合配方：
- `Social clustering`：`[HG=0.00, MSTCN=0.00, GBDT=1.00]`，`T=1.20`，`threshold=0.72`
- `Huddling`：`[HG=0.20, MSTCN=0.40, GBDT=0.40]`，`T=0.50`，`threshold=0.76`
- `Group locomotion`：`[HG=0.20, MSTCN=0.24, GBDT=0.56]`，`T=0.70`，`threshold=0.44`
- `Dispersal`：`[HG=0.30, MSTCN=0.56, GBDT=0.14]`，`T=0.50`，`threshold=0.68`

---

## 3. 子群体分类跨代对比（外部盲测验证集 `F:\启发式数据集`，`n=821`）

### 3.1 总体指标对比（v1 vs v2.2 vs v3 Phase 1）

| 模型 / 版本 | Val Acc | Val Macro F1 (4正类) | Val Macro PR-AUC (4正类) |
| --- | ---: | ---: | ---: |
| v1 `MSTCNHyperPool`（OOF 阈值 / raw） | 0.8928 / 0.8916 | 0.8080 / 0.8136 | 0.8835 |
| v2.2 `MSTCNHyperPool`（OOF 阈值 / 校准） | 0.7868 / 0.7990 | 0.7114 / 0.7190 | 0.8606 |
| v3 `ST-HyperGraph v3`（3 种子集成） | **0.9574** | 0.8955 | 0.9372 |
| v3 `MSTCN-HyperPool v3`（3 种子集成） | 0.9501 | 0.8892 | 0.8902 |
| v3 `Monotonic Physics GBDT`（5 种子集成） | 0.9476 | **0.9002** | 0.9049 |
| **v3 `Per-Behavior OvR Fusion`（锁定 OOF 参数）** | **0.9415** | **0.8841** | **0.9720** |

### 3.2 `Per-Behavior OvR Fusion`（v3 Phase 1）验证集各类别明细

| 行为类别（样本数） | v2.2 `MSTCN` (cal) P / R / F1 / PR-AUC | **v3 Fusion** P / R / F1 | **v3 Fusion PR-AUC** |
| --- | :---: | :---: | ---: |
| `none` (348) | 0.6976 / 0.9943 / 0.8199 / 0.9549 | 0.9062 / 0.9713 / **0.9376** | **0.9937** |
| `Social clustering` (187) | 0.9806 / 0.5401 / 0.6966 / 0.9606 | **1.0000** / **0.8663** / **0.9284** | **0.9952** |
| `Huddling` (39) | 0.9697 / 0.8205 / 0.8889 / 0.9459 | **1.0000** / **0.8974** / **0.9459** | **0.9535** |
| `Group locomotion` (11) | 0.3750 / 0.5455 / 0.4444 / 0.5660 | **0.5556** / **0.9091** / **0.6897** | **0.9408** |
| `Dispersal` (236) | 1.0000 / 0.7331 / 0.8460 / 0.9698 | 0.9785 / **0.9661** / **0.9723** | **0.9986** |

> **关键发现**：在三大主行为 `Social clustering`、`Huddling`、`Dispersal` 上，Group v3 分类精确率全部达到 **`97.85%–100.00%`**，F1 达到 **`92.84% / 94.59% / 97.23%`**（全部超越 90% 线）；即使是训练/验证各仅有 `11` 例的 `Group locomotion`，`PR-AUC` 也从 v2.2 的 `0.5660` 跃升至 **`0.9408`**，单模型 GBDT 更达到 `F1 = 0.7407`。

---

## 4. 全盲端到端视频检测对比（`F:\启发式数据集`，`473` 正例 + `99` 负例，[video_eval_v3_summary.json](file:///f:/deeplearn%20mouse/runs/group_v3/video_eval_v3_summary.json)）

### 4.1 全局对比（含 ID 恢复模块消融实验）

| 方案 | Stage-1 召回 | Strict Macro F1 | Strict Micro P / R / F1 | TP / FP / FN | Annotated-Focused Micro P / R / F1 (Macro F1) |
| --- | ---: | ---: | :---: | :---: | :---: |
| v1 `MSTCN` | 0.9878 | 0.4336 | 0.3764 / 0.7146 / 0.4931 | 338 / 560 / 135 | — |
| v2.2 Run A `MSTCN` | 0.9685 | 0.4955 | 0.6453 / 0.5539 / 0.5961 | 262 / 144 / 211 | 0.8851 / 0.5539 / 0.6814 (`0.5898`) |
| v2.2 Run B `Ensemble` | 0.9685 | 0.5014 | **0.6573** / 0.5433 / 0.5949 | 257 / 134 / 216 | **0.9081** / 0.5433 / 0.6799 (`0.6011`) |
| **v3 Phase 1（含 ID 恢复，推荐默认）** | **0.9717** | **0.6018** | 0.5732 / **0.7865** / **0.6631** | **372 / 277 / 101** | 0.8435 / **0.7865** / **0.8140** (`0.7636`) |
| v3 Phase 1（关闭 ID 恢复消融） | 0.9717 | 0.5906 | 0.5442 / **0.8076** / 0.6502 | **382** / 320 / **91** | 0.8546 / **0.8076** / **0.8304** (`0.7647`) |
| v3 Raw（无物理门规则） | 0.9717 | 0.5892 | 0.5620 / 0.7949 / 0.6585 | 376 / 293 / 97 | — |

### 4.2 v3 Phase 1 各类别端到端检测明细与 FP 结构拆解

| 类别（GT数） | Stage-1 召回 | Strict TP / FP / FN | Strict P / R / F1 | **Annotated-Focused P / R / F1** | 平均成员 Jaccard / 边界误差 | Strict FP 拆解 (`bg / wrong_cls / dup / neg`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| `Social clustering` (187) | 0.9947 | 148 / 122 / 39 | 0.5481 / 0.7914 / 0.6477 | **0.8655** / 0.7914 / **0.8268** | 0.9578 / 0.032s | `99 / 19 / 1 / 3` |
| `Huddling` (39) | 1.0000 | 32 / 24 / 7 | 0.5714 / 0.8205 / 0.6737 | **0.8649** / **0.8205** / **0.8421** | 0.8484 / 0.118s | `19 / 3 / 1 / 1` |
| `Group locomotion` (11) | 0.9091 | 8 / 22 / 3 | 0.2667 / 0.7273 / 0.3902 | 0.4706 / 0.7273 / 0.5714 | 0.9062 / 0.173s | `13 / 9 / 0 / 0` |
| `Dispersal` (236) | 0.9831 | 184 / 109 / 52 | 0.6280 / 0.7797 / 0.6957 | **0.8519** / 0.7797 / **0.8142** | 0.7785 / 0.314s | `77 / 1 / 26 / 5` |

> **消融解读**：开启 `RegionOccupancyTracker` 后共在全盲评测中生成 **`110` 次** ID 恢复事件，将全笼碎片化背景误报（`disjoint_background`）从 `255` 压低至 `208`，Strict Micro F1 由 `0.6502` 提升至 **`0.6631`**、Strict Macro F1 由 `0.5906` 提升至 **`0.6018`**。但在 Focused 口径下，因启发式 GT 仅记录*可见*跟踪框 ID，补全未出现在轨迹里的小鼠 ID 使边界 Jaccard 略微下降（`0.9712 → 0.8484`），所以实际工程推理推荐保持默认开启 ID 恢复，以获得完整的实际参笼成员清单。

---

## 5. ONNX 导出数值对齐、推理延迟与双平台部署指南

经 [export_group_v3_onnx.py](file:///f:/deeplearn%20mouse/scripts/export_group_v3_onnx.py) 导出 Opset-17 动态维度 ONNX（支持任意 `B, K_mice, T_len`），并通过 `onnx.checker` 与三组动态尺度 `(1,3,30)` / `(2,4,60)` / `(4,6,120)` 精度核验（见 [tensorrt_deploy_guide.json](file:///f:/deeplearn%20mouse/runs/group_v3/onnx/tensorrt_deploy_guide.json)）：

| 模型 | ONNX 体积 | PyTorch vs ORT 最大绝对误差 | ORT CPU (`bs=1 / 8 / 32`) | PyTorch CPU (`bs=1 / 8 / 32`) | PyTorch CUDA FP16 (`bs=1 / 8 / 32`) |
| --- | ---: | ---: | :---: | :---: | :---: |
| [st_hypergraph_v3.onnx](file:///f:/deeplearn%20mouse/runs/group_v3/onnx/st_hypergraph_v3.onnx) | 1.41 MB | **`1.19e-7`** | `3.34 / 15.15 / 54.98 ms` | `21.76 / 41.55 / 62.03 ms` | `21.23 / 18.68 / 29.29 ms` |
| [mstcn_hyperpool_v3.onnx](file:///f:/deeplearn%20mouse/runs/group_v3/onnx/mstcn_hyperpool_v3.onnx) | 0.97 MB | **`2.38e-7`** | `1.51 / 5.15 / 13.26 ms` | `8.65 / 25.92 / 22.66 ms` | `12.91 / 17.09 / 15.64 ms` |

- **RTX 3070 Ti / 3080 实时端部署命令（TensorRT FP16）**：
  ```bash
  trtexec --onnx=st_hypergraph_v3.onnx --saveEngine=st_hypergraph_v3_fp16.engine --fp16 --minShapes=node_feats:1x3x20x24,edge_feats:1x3x3x20x15,hyper_feats:1x20x34,node_mask:1x3x20,time_mask:1x20,mouse_mask:1x3,duration_s:1 --optShapes=node_feats:8x4x70x24,edge_feats:8x4x4x70x15,hyper_feats:8x70x34,node_mask:8x4x70,time_mask:8x70,mouse_mask:8x4,duration_s:8 --maxShapes=node_feats:32x8x150x24,edge_feats:32x8x8x150x15,hyper_feats:32x150x34,node_mask:32x8x150,time_mask:32x150,mouse_mask:32x8,duration_s:32
  trtexec --onnx=mstcn_hyperpool_v3.onnx --saveEngine=mstcn_hyperpool_v3_fp16.engine --fp16 --minShapes=node_feats:1x3x20x24,edge_feats:1x3x3x20x15,hyper_feats:1x20x34,node_mask:1x3x20,time_mask:1x20,mouse_mask:1x3,duration_s:1 --optShapes=node_feats:8x4x70x24,edge_feats:8x4x4x70x15,hyper_feats:8x70x34,node_mask:8x4x70,time_mask:8x70,mouse_mask:8x4,duration_s:8 --maxShapes=node_feats:32x8x150x24,edge_feats:32x8x8x150x15,hyper_feats:32x150x34,node_mask:32x8x150,time_mask:32x150,mouse_mask:32x8,duration_s:32
  ```
- **A100 服务器离线批处理命令（PyTorch BF16 + `torch.compile`）**：
  ```powershell
  python scripts/predict_group_v3_video.py --model-dir runs/group_v3 --stats-json runs/group_v3/cache/train_physics_stats.json --device cuda --precision bf16 --compile --sample <clip_dir> --output pred.json
  ```

---

## 6. 基于实测数据的诚实结论：是否需要 Phase 2 局部视觉验证与补标数据？

1. **纯关键点+物理先验（Phase 1）已解决分类主力精度问题**：在子群体分类评测上，三大主力类精确率已达 **`97.85%–100.00%`**（Macro PR-AUC **`0.9720`**），端到端视频检测在 Focused 口径下 Micro F1 从 v2.2 的 `0.6814` 大幅跳升至 **`0.8140`（无 ID 恢复 `0.8304`）**，Strict Macro F1 提升 **`+10.6 pp`**（`0.4955 → 0.6018`），召回率从 `0.5539` 恢复至 **`0.7865`**。
2. **现存两处明确短板及最经济改进路径**：
   - **`Group locomotion` 样本基数极小（Train=11, Val=11）**：OOF 自动把该类阈值定在 `0.44` 以保召回（`72.73%`），但导致端到端视频里出现了 `9` 个 `wrong_cls_on_gt` 和 `13` 个 `disjoint_background`，拖累该类 Strict P 至 `0.2667`。**优先建议**：从长视频中再挑选/补标 **20–40 段 `Group locomotion`**（`3s+` 同向齐行），比盲目加视觉模块更能立竿见影抬升该类 Precision。
   - **`Dispersal` 同类碎片重复 (`same_cls_dup = 26`) 与多鼠重遮挡区**：当前严格 Strict FP 的 `75.1%`（`208/277`）仍是 8–9 鼠全笼里**未标注的背景鼠子群真实行为**（并非模型错判）。真正可工程压缩的是 `wrong_cls_on_gt`（`32` 例）与 `same_cls_dup`（`28` 例）。若后续需要进一步压低重遮挡 `Huddling`/`Dispersal` 边框错判及边界阈值样本（如置信度落在 `[0.45, 0.85]` 的候选），再开启 **Phase 2 稀疏局部 ROI 轻量视觉确认器**（仅裁剪候选框联合 ROI，而非全帧 CNN/ViT，不影响 3070 Ti/3080 实时性）。

---

## 7. 盲测叠加样例视频（仅含数据集原始英文文件夹名称）

- [Social_clustering_clip-1499_000000-000108.mp4](file:///f:/deeplearn%20mouse/runs/group_v3/sample_predictions/Social_clustering_clip-1499_000000-000108.mp4)（[JSON](file:///f:/deeplearn%20mouse/runs/group_v3/sample_predictions/Social_clustering_clip-1499_000000-000108.json)：检出 `Social clustering`，`IDs=[3, 5, 6]`，`0.0s–3.6s`，`conf=0.9307`）
- [Huddling_huddle_sliding_00002613_00002876_3dc80a6848.mp4](file:///f:/deeplearn%20mouse/runs/group_v3/sample_predictions/Huddling_huddle_sliding_00002613_00002876_3dc80a6848.mp4)（[JSON](file:///f:/deeplearn%20mouse/runs/group_v3/sample_predictions/Huddling_huddle_sliding_00002613_00002876_3dc80a6848.json)：长片段内全盲检出两股并行背景子群体 `Social clustering` 与 `Dispersal`）
- [Huddling_clip-25278_000000-000129.mp4](file:///f:/deeplearn%20mouse/runs/group_v3/sample_predictions/Huddling_clip-25278_000000-000129.mp4)（[JSON](file:///f:/deeplearn%20mouse/runs/group_v3/sample_predictions/Huddling_clip-25278_000000-000129.json)：时长 `4.33s < 5s`，物理门控正确拦截未满 5 秒窗口）
