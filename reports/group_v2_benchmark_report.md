# 多鼠群体行为深度学习识别与精度重整报告（Group v2.2 vs v1）

## 1. 任务目标与 v2 精度重整核心升级

针对 Group v1 全盲端到端视频检测中的误报膨胀问题（473 段正例 + 99 段负例上总计 `FP = 560`、`Micro Precision = 0.3764`，其中 `synchrony` 误报 `230`、长 `Dispersal` 内部子滑窗误报 `huddle`/`synchrony`/`aggregation`），Group v2（含 v2.1 召回恢复与 v2.2 解码物理精修）在**零泄漏（严禁窥探 `F:\启发式数据集` 统计或调参）**约束下完成全链路重构：

1. **Train 专属硬负例挖掘与物理统计校准**（[group_data.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_data.py)、[build_group_v2_cache.py](file:///f:/deeplearn%20mouse/scripts/build_group_v2_cache.py)）：
   - 仅在 `F:\人工数据集`（`seed=42`）挖掘 `222` 条硬负例：`stage1_nontarget = 180`（11 类非目标行为的 Stage-1 候选子群体）、`dispersal_subwindow = 2`（严格非分散 `delta_sep_cm <= 2.0 & final_mean_sep_cm <= 15.0` 的 `Dispersal` 4.0–5.5s 子窗）、`corrupted_members = 40`（`1` 只 GT 鼠 + `2–3` 只邻近非 GT 鼠，`0.15 <= Jaccard < 0.30`）。
   - 由 `F:\人工数据集` 全部 `139` 段正例导出 [train_physics_stats.json](file:///f:/deeplearn%20mouse/runs/group_v2/cache/train_physics_stats.json)（11 项分离度与运动学分位数 `p05..p95`）。
2. **窗口级运动学与结构特征增强**（[group_features.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_features.py)、[group_models.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_models.py)）：
   - 保持严格 2D 旋转、平移与体长自校准尺度不变性，维度升级为 **`NODE = 21`（+3）、`EDGE = 14`（+3）、`HYPER = 30`（+8）**，新增窗口净位移（BL）、路径直度、紧凑/同步帧占比、成对净位移余弦 `cos_disp`、对数分离比 `log_d_ratio`、群体膨胀单调性 `disp_mono` 等特征，并同步更新 [group_train.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_train.py) 的尺度增强列索引。
3. **去双倍加权 + OOF 温度校准与精度均衡调参**（[group_train.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_train.py)）：
   - 取消 `WeightedRandomSampler` 叠加重采样，改用 `shuffle=True` + `power=0.55, max_weight=5.0` 温和逆频加权；在 4-Fold Train OOF 上拟合纯温度缩放（`prior_alpha=0.0`）与 `0.25..0.70` 精度/召回均衡阈值。
4. **Stage-1 收紧 + Train 校准物理门 + 时序包含跨类 NMS**（[group_video.py](file:///f:/deeplearn%20mouse/mouse_behavior/group_video.py)、[predict_group_video.py](file:///f:/deeplearn%20mouse/scripts/predict_group_video.py)）：
   - Stage-1 候选去重（`Jaccard >= 0.80`，单窗上限 `12`）与 `Dispersal` 扩张图 seeding（`d_start_init < 2.6` 及两档扩张边图），将盲测每段候选数压低至 **`median = 3.0, mean = 7.57, p90 = 20.9, max = 77`**（v1 尾长达 `248`），同时保持 **Macro 候选召回率 `96.85%`**。
   - 集成 **时序包含跨类 NMS**（`t_contain >= 0.75 & ov_coef >= 0.65` 抑制被长 `dispersion` 包含的短子事件）、**同类包含去重**（`(t_iou >= 0.30 or t_contain >= 0.70) and ov_coef >= 0.50`）、**次优合规类别物理回退**，以及包含 `synchrony` **非分散约束（`delta_sep_cm <= 4.0`, `sep_ratio <= 1.30`）** 与 `pair_disp_cos`/`sync_frac`/`mean_speed_bl_s` 在内的 Train 校准物理门控。

---

## 2. 数据划分与零泄漏审计（Train vs Val）

- **训练集 `F:\人工数据集`**（`1920×1080`，~30.01 Hz，躯干像素中位数 `48.06 px`，`13` 个会话）：
  - **535 条** = **153 条正样本**（`aggregation=19, huddle=88, synchrony=11, dispersion=35`，来自 `139` 段正例片段）+ **382 条负样本**（`160` 条随机负例 + `222` 条硬负例）。
- **外部验证集 `F:\启发式数据集`**（`1280×1024`，30.0 Hz，躯干像素中位数 `40.83 px`，`3` 个会话）：
  - **821 条** = **473 条正样本**（`aggregation=187, huddle=39, synchrony=11, dispersion=236`）+ **348 条负样本**。
- **零泄漏审计结果**（[cache_audit.json](file:///f:/deeplearn%20mouse/runs/group_v2/cache/cache_audit.json) 与独立校验）：
  - `overlap_all_sessions = []`（`13` Train vs `3` Val 会话重叠 = **`0`**），`clip_id` 重叠 = **`0`**。
  - `runs/group_v2/cache/val_samples.pkl` 与 v1 `val_samples.pkl` **逐条完全一致（`val == v1_val: True`）**，且 `runs/group_v1/` 与 [group_v1_summary.json](file:///f:/deeplearn%20mouse/reports/group_v1_summary.json) 保持原样未修改。

---

## 3. 子群体分类模型对比：v1 vs v2（4-Fold Train CV & 外部验证集）

三套模型均在 **Google Colab `gpu_t4`（Tesla T4，`epochs=50`, `batch_size=32`, `dim=64`）** 完成 4 折交叉验证 + 3 种子全量训练，训练结束后云端实例全部释放（`Remaining runtimes after cleanup: {}`）。严格按 4-Fold Train CV 选型，**`MSTCNHyperPool`** 取得单模型最高 4 类 PR-AUC（`0.7422`）与 Macro F1（`0.7211`），**`Ensemble (0.65 ST + 0.35 MSTCN)`** 取得最高 Train CV Macro F1（`0.7281`）。

| 模型架构 | 版本 | 参数量 | Train 4-Fold CV Acc (OOF) | Train CV Macro F1 (4类 OOF) | Train CV PR-AUC (4类) | Val Acc (raw / OOF阈值) | Val Macro F1 (4类 raw / cal / OOF阈值) | Val PR-AUC (4类) |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `STHyperGraphTransformer` | v1 | 307,290 | 0.9322 | 0.7628 | 0.6951 | 0.8599 / 0.8112 | 0.7451 / — / 0.6859 | 0.8792 |
| `STHyperGraphTransformer` | v2 | 308,570 | 0.9065 | 0.7117 | 0.6595 | 0.7576 / 0.7442 | 0.6509 / 0.6498 / 0.6493 | 0.8394 |
| **`MSTCNHyperPool`（主力单模型）** | v1 | 202,930 | 0.9249 | 0.7699 | 0.7385 | 0.8916 / 0.8928 | 0.8136 / — / 0.8080 | 0.8835 |
| **`MSTCNHyperPool`（主力单模型）** | **v2** | **203,730** | **0.8804** | **0.7211** | **0.7422** | **0.7990 / 0.7868** | **0.7009 / 0.7190 / 0.7114** | **0.8606** |
| `SkeleTRLongWindow` | v1 | 357,780 | 0.9225 | 0.7236 | 0.7481 | 0.9086 / 0.8952 | 0.8007 / — / 0.7954 | 0.9134 |
| `SkeleTRLongWindow` | v2 | 359,060 | 0.8804 | 0.6998 | 0.6432 | 0.7893 / 0.7613 | 0.6884 / 0.6963 / 0.6508 | 0.8779 |
| `Ensemble (0.65 ST + 0.35 MSTCN)` | v1 | — | — | 0.7708 | — | 0.8721 / — | 0.7568 / — / 0.7188 | 0.8900 |
| `Ensemble (0.65 ST + 0.35 MSTCN)` | v2 | — | 0.9047 | **0.7281** | 0.6889 | 0.7734 / 0.7613 | 0.6715 / — / 0.6583 | 0.8532 |

### `MSTCNHyperPool`（v2，3 种子集成，T=0.65）外部验证集 `F:\启发式数据集` 各类别明细

| 类别 | 样本数 | OOF 阈值 (`[0.375, 0.55, 0.625, 0.70]`) P / R / F1 | 温度校准 argmax P / R / F1 | PR-AUC (AP) |
| --- | ---: | :---: | :---: | ---: |
| `none`（负例） | 348 | 0.6758 / **0.9943** / 0.8047 | 0.6976 / **0.9943** / 0.8199 | 0.9549 |
| `aggregation`（社会聚集） | 187 | **0.9811** / 0.5561 / 0.7099 | **0.9806** / 0.5401 / 0.6966 | **0.9606** |
| `huddle`（扎堆） | 39 | **0.9688** / 0.7949 / 0.8732 | **0.9697** / 0.8205 / 0.8889 | **0.9459** |
| `synchrony`（群体同步运动） | 11 | 0.4545 / 0.4545 / 0.4545 | 0.3750 / 0.5455 / 0.4444 | 0.5660 |
| `dispersion`（群体分散） | 236 | **1.0000** / 0.6780 / 0.8081 | **1.0000** / 0.7331 / 0.8460 | **0.9698** |

---

## 4. 全盲端到端视频检测对比（v1 vs v2.2，`473` 正例 + `99` 负例）

在 `F:\启发式数据集` 全部 **473 段正例 + 99 段非目标背景视频** 上执行不提供真实 `mouse_ids` 的全盲检测（均仅加载 Train OOF 校准参数与 [train_physics_stats.json](file:///f:/deeplearn%20mouse/runs/group_v2/cache/train_physics_stats.json)，未在 Val 上调参）：
- v1 基线：[runs/group_v1/video_eval_summary.json](file:///f:/deeplearn%20mouse/runs/group_v1/video_eval_summary.json)
- v2.2 Run A（`mstcn_hyperpool`）：[runs/group_v2/video_eval_summary.json](file:///f:/deeplearn%20mouse/runs/group_v2/video_eval_summary.json)
- v2.2 Run B（`0.65 ST + 0.35 MSTCN` 集成）：[runs/group_v2/video_eval_ensemble_summary.json](file:///f:/deeplearn%20mouse/runs/group_v2/video_eval_ensemble_summary.json)
- v2.2 Run C（`0.90 MSTCN + 0.10 ST` 混合）：[runs/group_v2/video_eval_blend90_summary.json](file:///f:/deeplearn%20mouse/runs/group_v2/video_eval_blend90_summary.json)

### 4.1 全局汇总对比（Strict Full-Clip vs Annotated-Focused）

| 方案 | Stage-1 候选召回 | Strict Macro F1 (Raw) | Strict Micro P | Strict Micro R | Strict Micro F1 | TP / FP / FN | Annotated-Focused Micro P / F1 (Macro F1) |
| --- | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **v1 `MSTCNHyperPool`** | 0.9878 | 0.4336 (0.4254) | 0.3764 | **0.7146** | 0.4931 | 338 / 560 / 135 | — |
| **v2.2 Run A `MSTCNHyperPool`** | 0.9685 | 0.4955 (0.4816) | 0.6453 | **0.5539** | **0.5961** | **262** / 144 / 211 | 0.8851 / **0.6814** (`0.5898`) |
| **v2.2 Run B `0.65 ST + 0.35 MSTCN`** | 0.9685 | **0.5014** (0.4802) | **0.6573** | 0.5433 | 0.5949 | 257 / **134** / 216 | **0.9081** / 0.6799 (**`0.6011`**) |
| **v2.2 Run C `0.90 MSTCN + 0.10 ST`** | 0.9685 | 0.4935 (0.4827) | 0.6482 | 0.5455 | 0.5924 | 258 / 140 / 215 | 0.8866 / 0.6754 (`0.5866`) |

- **误报削减 `3.9x–4.2x`**：总 FP 从 v1 的 `560` 降至 **`134`（Run B）– `144`（Run A）**；Strict Micro Precision 从 `0.3764` 跃升至 **`0.6573`（+28.1 pp）**，Strict Micro F1 从 `0.4931` 跃升至 **`0.5961`（+10.3 pp）**，Run B Strict Macro Event F1 突破 **`0.5014`**，Annotated-Focused Micro Precision 达 **`0.9081`**（Macro F1 **`0.6011`**）。
- **物理规则 + 时序包含 NMS 稳定正增益**：三组运行在启用严格物理门与时序包含 NMS 后，Strict Macro F1 均高于 Raw Model Events（Run B `0.5014 vs 0.4802`，Run A `0.4955 vs 0.4816`，Run C `0.4935 vs 0.4827`），且在 99 段负例视频上总计仅 `2–3` 次误报。

### 4.2 各类别全盲检测对比（Strict Full-Clip + Annotated-Focused）

| 类别 (GT数) | 版本/方案 | Stage-1 召回 | TP / FP / FN | Strict P | Strict R | Strict F1 | Focused P / F1 | 平均成员 Jaccard | 边界误差 |
| --- | --- | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `aggregation` (187) | v1 `MSTCN` | 0.9893 | 126 / 145 / 61 | 0.4649 | **0.6738** | 0.5502 | — | 0.9425 | 0.012s |
| `aggregation` (187) | **v2.2 Run A `MSTCN`** | **0.9947** | 94 / 45 / 93 | 0.6763 | 0.5027 | **0.5767** | 0.8785 / **0.6395** | 0.9590 | **0.011s** |
| `aggregation` (187) | v2.2 Run B `Ensemble` | **0.9947** | 80 / **27** / 107 | **0.7477** | 0.4278 | 0.5442 | **0.9091** / 0.5818 | **0.9725** | **0.011s** |
| `aggregation` (187) | v2.2 Run C `Blend90` | **0.9947** | 93 / 44 / 94 | 0.6788 | 0.4973 | 0.5741 | 0.8774 / 0.6348 | 0.9586 | **0.011s** |
| `huddle` (39) | v1 `MSTCN` | 1.0000 | 33 / 70 / 6 | 0.3204 | **0.8462** | 0.4648 | — | 0.9697 | 0.039s |
| `huddle` (39) | **v2.2 Run A / B / C** | **1.0000** | 29 / **22** / 10 | **0.5686** | 0.7436 | **0.6444** | **0.9667** / **0.8406** | **0.9828** | **0.008–0.009s** |
| `synchrony` (11) | v1 `MSTCN` | **1.0000** | 8 / 230 / 3 | 0.0336 | **0.7273** | 0.0643 | — | 0.8438 | 0.010s |
| `synchrony` (11) | v2.2 Run A `MSTCN` | 0.9091 | 2 / **19** / 9 | 0.0952 | 0.1818 | 0.1250 | 0.1429 / 0.1600 | 0.8750 | 0.017s |
| `synchrony` (11) | **v2.2 Run B `Ensemble`** | 0.9091 | 3 / 23 / 8 | **0.1154** | 0.2727 | **0.1622** | **0.2000** / **0.2308** | **0.9167** | 0.017s |
| `synchrony` (11) | v2.2 Run C `Blend90` | 0.9091 | 2 / **19** / 9 | 0.0952 | 0.1818 | 0.1250 | 0.1429 / 0.1600 | 0.8750 | 0.017s |
| `dispersion` (236) | v1 `MSTCN` | 0.9619 | 171 / 115 / 65 | 0.5979 | **0.7246** | **0.6552** | — | 0.8162 | 0.615s |
| `dispersion` (236) | v2.2 Run A `MSTCN` | **0.9703** | 137 / 58 / 99 | 0.7026 | 0.5805 | 0.6357 | 0.9448 / 0.7192 | **0.8639** | 0.101s |
| `dispersion` (236) | **v2.2 Run B `Ensemble`** | **0.9703** | 145 / 62 / 91 | 0.7005 | 0.6144 | 0.6546 | **0.9667** / **0.7513** | 0.8592 | 0.135s |
| `dispersion` (236) | v2.2 Run C `Blend90` | **0.9703** | 134 / **55** / 102 | **0.7090** | 0.5678 | 0.6306 | 0.9504 / 0.7109 | 0.8628 | **0.058s** |

### 4.3 残余误报结构拆解（Run A / B / C 对比，[forensic_fp_summary.json](file:///f:/deeplearn%20mouse/runs/group_v2/forensic_fp_summary.json)）

| 误报类型 | Run A `MSTCN` (144) | Run B `Ensemble` (134) | Run C `Blend90` (140) | Run A 各类别分布 (`agg / huddle / sync / disp`) |
| --- | ---: | ---: | ---: | :---: |
| `disjoint_background`（同屏未标注背景鼠） | **108** (75.0%) | **105** (78.4%) | **105** (75.0%) | `31 / 21 / 7 / 49` |
| `wrong_cls_on_gt`（命中 GT 组但类别判错） | **26** (18.1%) | **22** (16.4%) | **26** (18.6%) | `13 / 1 / 12 / 0` |
| `same_cls_dup`（同类分段重复检出） | **8** (5.6%) | **4** (3.0%) | **7** (5.0%) | `0 / 0 / 0 / 8` |
| `neg_clip_fp`（99 段负例视频误报） | **2** (1.4%) | **3** (2.2%) | **2** (1.4%) | `1 / 0 / 0 / 1` |

---

## 5. 两项结构性数据上限与后续扩数建议

1. **`synchrony`（`Group locomotion`）极低正样本支持度上限（`n=11`）**：
   - `F:\人工数据集` 训练集与 `F:\启发式数据集` 验证集均只有 **`11` 段** `Group locomotion` 正例；在全盲 `572` 段评测视频（`473` 正 + `99` 负）中先验占比仅 **`11 / 572 = 1.92%`**。
   - 经 v2.2 物理门控（含 `delta_sep_cm <= 4.0`, `sep_ratio <= 1.30`, `pair_disp_cos >= 0.533` 等）与精度重整后，`synchrony` 误报已从 v1 的 `230` 大幅削减 **`10–12x` 至 `19–23`**（`neg_clip_fp = 0`）；但由于极低先验下 `wrong_cls_on_gt` 仍有 `12` 个且正例仅 `11` 段，独立模型校准已逼近信息论上限，需补充约 **30–50 段** `Group locomotion` 人工正例方能实质抬升独立 `synchrony` F1。
2. **8–9 鼠单标注场景的 `disjoint_background` 评测上限**：
   - 在 `F:\启发式数据集` 多鼠视频中同屏存在 `8–9` 只活跃小鼠，但每段仅标注 `1` 个目标子群体事件。v2.2 残余 Strict FP 中 **`75%–78%`（105–108 个）** 为空间完全不重叠的背景鼠自发行为（`disjoint_background`），而针对 GT 群体位置的 `wrong_cls_on_gt` 仅 `22–26` 个——因此在 Annotated-Focused 口径下，Run B 精确率已达 **`90.81%`**（`huddle=96.67%`、`dispersion=96.67%`、`aggregation=90.91%`）。

---

## 6. 新视频盲检叠加样例与推理命令

已在 `runs/group_v2/sample_predictions/` 生成两个盲检叠加视频与 JSON：
- **分散样例**：[demo_dispersal_v2_overlay.mp4](file:///f:/deeplearn%20mouse/runs/group_v2/sample_predictions/demo_dispersal_v2_overlay.mp4) 与 [demo_dispersal_v2.json](file:///f:/deeplearn%20mouse/runs/group_v2/sample_predictions/demo_dispersal_v2.json)（检出 `[1,7,8,9]` `dispersion`, `0.0–14.1s`, `conf=0.9996`, `final_mean_sep=60.31 cm`, `delta=+40.03 cm`；以及同屏 `[2,4,5]` `dispersion`, `0.0–14.1s`, `conf=0.9502`, `final_mean_sep=61.61 cm`）。
- **扎堆样例**：[demo_huddle_v2_overlay.mp4](file:///f:/deeplearn%20mouse/runs/group_v2/sample_predictions/demo_huddle_v2_overlay.mp4) 与 [demo_huddle_v2.json](file:///f:/deeplearn%20mouse/runs/group_v2/sample_predictions/demo_huddle_v2.json)（检出 `[1,8,9]` `huddle`, `0.0–15.0s`, `conf=0.9993`, `final_mean_sep=5.81 cm`, `compact_frac=1.0`）。

```powershell
& "D:\Anaconda3\envs\pytorch\python.exe" scripts/predict_group_video.py `
  --checkpoints runs/group_v2/mstcn_hyperpool/seed_0.pt runs/group_v2/mstcn_hyperpool/seed_1.pt runs/group_v2/mstcn_hyperpool/seed_2.pt `
  --stats-json runs/group_v2/cache/train_physics_stats.json `
  --sample "<视频四文件样本目录>" `
  --output predictions_group_v2.json `
  --render-video predictions_overlay_v2.mp4 `
  --device cuda
```

---

## 7. 自动化测试与验证结论

- 扩充后的 [test_group_v2_pipeline.py](file:///f:/deeplearn%20mouse/tests/test_group_v2_pipeline.py)（10 项测试）覆盖：`NODE=21 / EDGE=14 / HYPER=30` 维度与 2D 旋转平移不变性、3 套模型前向/梯度/置换不变性、Stage-1 候选去重与全窗 `Dispersal` 扩张图、时序包含跨类 NMS（`t_contain >= 0.75 & ov_coef >= 0.65`）及同类去重（`ov_coef >= 0.50 & (t_iou >= 0.30 or t_contain >= 0.70)`）、Train 校准物理门控（含 `pair_disp_cos`、`synchrony` 非分散 `delta_sep_cm <= 4.0 & sep_ratio <= 1.30`、次优类别回退）以及尺度增强列物理一致性。
- 全仓测试 `"D:\Anaconda3\envs\pytorch\python.exe" -m pytest -q`：**`150 passed in 16.66s`**（0 failed, 0 skipped）。
