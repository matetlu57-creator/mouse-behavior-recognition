# 多鼠二维七点姿态个体行为识别（Grooming & Rear/Climb）基准评测报告

- **生成时间**：2026-11-23（UTC 2026-11-22T19:01:20Z）
- **评估硬件**：NVIDIA GeForce RTX 3060 Laptop GPU（CUDA）
- **Python / 框架环境**：`D:\Anaconda3\envs\pytorch\python.exe`（PyTorch + CUDA，UTF-8 环境封装 [run_py.ps1](file:///f:/deeplearn%20mouse/scripts/run_py.ps1)）
- **核心产出文件**：
  - 统一评估脚本：[scripts/evaluate_suite.py](file:///f:/deeplearn%20mouse/scripts/evaluate_suite.py)
  - 结构化指标汇总 JSON：[reports/individual_benchmark_summary.json](file:///f:/deeplearn%20mouse/reports/individual_benchmark_summary.json)
  - 零泄漏数据集清单：[manifests/individual_ds1_ds2.json](file:///f:/deeplearn%20mouse/manifests/individual_ds1_ds2.json)
  - 数据集划分与 Preflight 审计：[reports/dataset_split_audit.json](file:///f:/deeplearn%20mouse/reports/dataset_split_audit.json)

---

## 1. 执行摘要与核心结论

本次评测在严格按录制会话（`session_id`）与源视频（`source_video`）零泄漏隔离的 DS1+DS2 合并个体行为数据集（共 1,369 段视频片段，其中 1,172 段进入 `train / val / test` 监督，197 段群体与方向未决样本设为 `audit_only`）上，使用完全一致的 53 维单鼠几何与运动学特征、61 帧对称时间上下文（30 Hz 下对应 2.03 秒）及统一优化器超参，对四种个体行为时序模型（**Plain TCN**、**MultiScale TCN**、**BiLSTM**、**Transformer**）进行了端到端 GPU 训练与独立验证/测试集评测。

### 核心结论概览

1. **官方 CLI 交叉核验 100% 吻合**：[scripts/evaluate_suite.py](file:///f:/deeplearn%20mouse/scripts/evaluate_suite.py) 独立计算的四模型在 `val` 与 `test` 上的帧级 `Loss`、`TP`、`FP`、`FN`、`known_count`、`Precision`、`Recall`、`F1@0.5` 与 `Macro F1@0.5`，与官方 CLI 导出的 `runs/individual/<model>/eval_{val,test}.json` **逐项完全一致（零误差，`all_matched_identically = true`）**。
2. **模型综合排名（Test 帧级 Macro F1@0.5）**：
   - **第 1 名：`tcn`（Plain TCN）** —— Test 帧级 **Macro F1@0.5 = 0.6504**（`grooming` F1 = `0.6677`，`rear_climb` F1 = `0.6331`），Test Macro PR-AUC = **0.5965**，Macro ROC-AUC = **0.8903**；片段级（`mean_prob` @ 0.5）**Macro F1 = 0.7373**（Macro PR-AUC = **0.7376**，Macro ROC-AUC = **0.9484**）。
   - **第 2 名：`multiscale_tcn`** —— Test 帧级 **Macro F1@0.5 = 0.5840**（`grooming` F1 = **0.6728** [全场最高]，`rear_climb` F1 = `0.4951`），Test BCE Loss = **0.3817**（全场最低），Macro PR-AUC = `0.4930`，Macro ROC-AUC = `0.8636`；片段级（`mean_prob` @ 0.5）Macro F1 = `0.6359`。
   - **第 3 名：`bilstm`** —— Test 帧级 **Macro F1@0.5 = 0.5766**（`grooming` F1 = `0.5769`，`rear_climb` F1 = `0.5763`；应用验证集校准阈值后提升至 **0.5978**），Test Macro PR-AUC = `0.5206`（全场第 2），Macro ROC-AUC = `0.8563`；片段级（`mean_prob` @ 0.5）Macro F1 = `0.6871`（全场第 2）。
   - **第 4 名：`transformer`** —— Test 帧级 **Macro F1@0.5 = 0.5352**（`grooming` F1 = `0.5969`，`rear_climb` F1 = `0.4734`），Macro PR-AUC = `0.4213`，Macro ROC-AUC = `0.8414`；片段级（`mean_prob` @ 0.5）Macro F1 = `0.6594`。
3. **MultiScale TCN 相比 Plain TCN 是否带来提升？**
   - **结论：在帧级交叉熵损失（BCE Loss）和 `grooming` 单类 F1@0.5 上有小幅提升，但在 `rear_climb` 召回率与整体 Macro F1 / PR-AUC 上未超过 Plain TCN（出现退化）。**
   - **具体表现**：`multiscale_tcn` 取得了最低的验证集损失（`0.3581` vs `tcn` `0.3847`）和最低的测试集损失（`0.3817` vs `tcn` `0.4186`），且测试集 `grooming` F1@0.5 从 `0.6677` 微增至 `0.6728`（TP 从 4,839 增至 4,886）。然而其测试集 `rear_climb` 的召回率从 Plain TCN 的 `74.31%`（TP=3,523）下降至 `54.23%`（TP=2,571），导致 `rear_climb` F1@0.5 从 `0.6331` 降至 `0.4951`，整体测试集帧级 Macro F1@0.5 低 `6.64` 个百分点（`0.5840` vs `0.6504`）。即便使用验证集校准的最优阈值（`grooming=0.34, rear_climb=0.33`），其测试集 Macro F1 为 `0.5891`，仍低于 Plain TCN（`0.6508`）。
   - **机理原因**：MultiScale TCN 将 4 个不同膨胀率残差块（感受野分别为 5、13、29、61 帧）的特征直接拼接后输入线性分类头。短感受野（5/13 帧）特征增强了对 `grooming` 局部高频头爪抖动的敏感度并改善了多数负样本帧的对数似然（Loss 更低），但削弱了 `rear_climb` 依赖的完整 61 帧长时程身体伸展-直立-回落上下文表征，并在近距社交鼻触（`Snout-head_contact`）中诱发了更多 `rear_climb` 假阳性（1,820 帧 vs Plain TCN 1,342 帧）。此外，多尺度特征拼接使测试集峰值显存从 `561.02 MB` 增至 `937.16 MB`，单轮训练耗时从 `12.28s` 增至 `21.28s`。因此，**Plain TCN 是当前个体行为识别的最优生产基线**。
4. **负样本混淆（Negative Confusion）核心发现**：
   - 所有模型对**伴随明显位移的动态负样本（`Moving`、`Locomotion`、`Chasing`、`Approach`、`Attack`）区分能力极强**：以 `tcn` 为例，`grooming` 在 `Moving`（807 帧）、`Locomotion`（2,406 帧）、`Chasing`（971 帧）、`Approach`（1,672 帧）上的帧级误报率均为 **0.00%**，在 `Attack`（935 帧）上仅为 **1.93%**。
   - **假阳性高度集中在近距社交鼻触（`Snout-head_contact`、`Snout-rear_contact`）与静止（`Static`）**：在 `tcn` 测试集全部 4,052 个 `grooming` 误报帧中，**`Snout-head_contact` 占 2,722 帧（67.18%，该目录误报率 32.32%）**、**`Static` 占 789 帧（19.47%，该目录误报率 18.95%）**、**`Rearing` 跨类负例占 475 帧（11.72%，误报率 10.02%）**，三者合计占 `grooming` 全部误报帧的 **98.37%**；在全部 2,866 个 `rear_climb` 误报帧中，**`Snout-head_contact` 占 1,342 帧（46.82%，误报率 15.93%）**、**`Snout-rear_contact` 占 760 帧（26.52%，该目录误报率达 45.27%）**、**`Static` 占 452 帧（15.77%，误报率 10.85%）**，三者合计占 `rear_climb` 全部误报帧的 **89.11%**。根本原因在于当前 53 维特征仅为**单鼠自身躯干中心化特征**，缺乏**多鼠相对间距/接触特征**与**笼壁/边界绝对位置特征**。

---

## 2. 数据集构建、零泄漏划分与 Phase 1 审计结果

### 2.1 数据源与严密监督规则

清单构建脚本 [scripts/build_individual_manifest.py](file:///f:/deeplearn%20mouse/scripts/build_individual_manifest.py) 只读扫描以下两个原始数据集目录，生成 [manifests/individual_ds1_ds2.json](file:///f:/deeplearn%20mouse/manifests/individual_ds1_ds2.json) 与 [reports/dataset_split_audit.json](file:///f:/deeplearn%20mouse/reports/dataset_split_audit.json)：

- **DS1**（`F:\mouse_behavior_cleaned_dataset_20261121`）：共 **764** 段，`allow_unreviewed_annotations = true`。
- **DS2**（`E:\鼠行为数据集_人工清洗完成_605段_20261024\dataset`）：共 **605** 段，`allow_unreviewed_annotations = false`（全部经过人工确认）。
- **严格负例覆盖（Never Supervise Unannotated Bystanders）**：
  - `Grooming`、`Rearing`、`Static`、`Moving`、`Locomotion`、`Attack`、`Chasing`、`Group locomotion`（共 877 段）：仅将 `annotation.mouse_ids` 中明确标注的参与鼠纳入 `[0, frame_count)` 的 `individual_coverage`（覆盖 `["grooming", "rear_climb"]`），同场未标注旁观鼠保持 `frame_known = False`，绝不当作负例。
  - `Approach`（共 64 段）：仅监督 `role_name == "Approaching"` 的主动接近鼠，被接近鼠（`Approached`）及旁观鼠保持未知。
  - `Snout-head_contact` 与 `Snout-rear_contact`（共 237 段）：仅监督 `role_name == "Snout_contacting"` 的主动鼻触鼠（231 段有效）；其中 5 段存在 `ContactPairParticipant_DirectionUnresolved`、1 段缺失 `Snout_contacting` 轨迹 ID，均自动划入 `audit_only` 且 `individual_coverage = []`。
  - 5 类群体/空间分布行为（`Huddling` 74 段、`Dispersal` 35 段、`Together` 35 段、`Isolation` 28 段、`Social clustering` 19 段，共 191 段）：全部划入 `audit_only` 且 `individual_coverage = []`。
  - **轨迹有效性核查**：1,172 段受监督片段中，所有被覆盖 `track_id` 在 `tracks.json` 中均存在 `>=1` 帧有效关键点（置信度 `>= 0.2`），**丢弃片段数为 0（丢弃率 0.00%）**。

### 2.2 会话级零泄漏划分与 Preflight 统计表

| 划分 (Split) | 录制会话数 | 源视频数 | 片段数 (Clips) | 受监督鼠-片段数 | 总帧数 | `grooming` 正例帧 | `grooming` 负例帧 | `rear_climb` 正例帧 | `rear_climb` 负例帧 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **train** | 8 | 18 | 714 | 817 | 94,379 | 27,941 | 69,737 | 36,127 | 61,551 |
| **val** | 2 | 5 | 140 | 148 | 12,185 | 2,331 | 10,646 | 3,143 | 9,834 |
| **test** | 3 | 7 | 318 | 345 | 27,784 | 5,604 | 25,797 | 4,741 | 26,660 |
| **audit_only** | 12 | 25 | 197 | 0 | 65,300 | 0 | 0 | 0 | 0 |
| **合计** | **13** | **30** | **1,369** | **1,310** | **199,648** | **35,876** | **106,180** | **44,011** | **98,045** |

- **零泄漏验证**：`train`（8 个会话）、`val`（`WIN_20260920_09_26_52_Pro`, `large_arena_2`）、`test`（`WIN_20260920_10_31_19_Pro`, `WIN_20260919_09_37_00_Pro`, `WIN_20260822_14_13_59_Pro`）两两之间的 `session_id` 交集为 `[]`，`source_video` 交集为 `[]`。
- **代码与向后兼容优化审计**：[mouse_behavior/data.py](file:///f:/deeplearn%20mouse/mouse_behavior/data.py) 新增 `cache_in_memory`（并在 [mouse_behavior/cli.py](file:///f:/deeplearn%20mouse/mouse_behavior/cli.py) `predict()` 中安全弹出），[mouse_behavior/engine.py](file:///f:/deeplearn%20mouse/mouse_behavior/engine.py) 新增 `eval_mask` 与 `window_batch_size` 仅在活跃观测监督坐标上执行 BiLSTM/Transformer 滑窗 gather-scatter（与全序列滑窗参考输出在 `rtol=1e-5, atol=1e-6` 内严格一致，无标签推理时自动回退全帧评估）。全套回归测试 `pytest -q` **130 passed in 13.41s**，原始 `configs/*.json` 6 个配置文件 SHA256 校验零改动。

---

## 3. 四模型系统效率与准确率基准对比

### 3.1 系统与训练/推理效率指标

所有模型均使用统一实验配置（`seed=42, batch_size=8, epochs=80, patience=15, threshold=0.5, context_frames=61, window_batch_size=512, AdamW lr=1e-3, weight_decay=1e-4`）在 RTX 3060 Laptop GPU 上单进程顺序训练与评估：

| 模型 (`model.name`) | 参数量 (Params) | 最佳轮次 / 完成轮次 | 最佳验证集 Loss | 训练总耗时 (s) | 单轮训练耗时 (s/epoch) | Val 推理延迟 (ms/clip) | Test 推理延迟 (ms/clip) | CUDA 峰值显存 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tcn`** | 100,290 | 40 / 55 | 0.38469 | 675.245 | 12.277 | 6.2887 | 4.6923 | 561.023 |
| **`multiscale_tcn`** | 100,674 | 21 / 36 | **0.35807** | 766.183 | 21.283 | **3.5150** | **3.9067** | 937.157 |
| **`bilstm`** | 95,810 | 26 / 41 | 0.40489 | 626.012 | 15.269 | 6.1220 | 5.9023 | 354.722 |
| **`transformer`** | **70,658** | 20 / 35 | 0.41205 | **363.979** | **10.399** | 4.3988 | 4.6611 | **322.247** |

> [!NOTE]
> - 训练耗时来自训练阶段实测记录 [runs/individual/training_timings.json](file:///f:/deeplearn%20mouse/runs/individual/training_timings.json)。
> - 推理延迟（`ms/clip`）与 CUDA 峰值显存（`torch.cuda.max_memory_allocated()`）在数据集缓存预热完成后通过 `torch.cuda.synchronize()` 与 `torch.cuda.reset_peak_memory_stats()` 实测。

---

### 3.2 帧级（Frame-Level）验证集与测试集表现

- **验证集（Val）**：共 140 段（148 个受监督鼠-片段），每类 12,977 个已知监督帧（`grooming` 正例 2,331 / 负例 10,646；`rear_climb` 正例 3,143 / 负例 9,834）。
- **测试集（Test）**：共 318 段（345 个受监督鼠-片段），每类 31,401 个已知监督帧（`grooming` 正例 5,604 / 负例 25,797；`rear_climb` 正例 4,741 / 负例 26,660）。

#### 表 3.2A：验证集（Val）帧级指标与最优 F1 阈值校准

| 模型 | Val Loss | `grooming` P / R / F1@0.5 | `grooming` PR-AUC / ROC-AUC | `rear_climb` P / R / F1@0.5 | `rear_climb` PR-AUC / ROC-AUC | Macro P / R / F1@0.5 | Macro PR-AUC / ROC-AUC | Val 校准最优阈值 (`groom`, `rear`) | Val 校准后 Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tcn`** | 0.38469 | 0.6562 / 0.6182 / **0.6366** | 0.6934 / 0.9033 | 0.6136 / **0.6866** / **0.6480** | **0.6281** / **0.8460** | 0.6349 / **0.6524** / **0.6423** | **0.6607** / **0.8747** | `(0.56, 0.52)` | **0.6453** |
| **`multiscale_tcn`** | **0.35807** | 0.6801 / 0.5663 / 0.6180 | **0.6996** / **0.9013** | **0.6151** / 0.5730 / 0.5933 | 0.6033 / 0.8296 | **0.6476** / 0.5696 / 0.6056 | 0.6514 / 0.8655 | `(0.34, 0.33)` | 0.6369 |
| **`bilstm`** | 0.40489 | **0.6906** / 0.5315 / 0.6007 | 0.6661 / 0.8778 | 0.5656 / 0.5857 / 0.5755 | 0.5292 / 0.7968 | 0.6281 / 0.5586 / 0.5881 | 0.5977 / 0.8373 | `(0.30, 0.40)` | 0.6030 |
| **`transformer`** | 0.41205 | 0.5827 / 0.4565 / 0.5119 | 0.5366 / 0.8477 | 0.5566 / 0.6195 / 0.5864 | 0.5337 / 0.8001 | 0.5696 / 0.5380 / 0.5491 | 0.5352 / 0.8239 | `(0.17, 0.38)` | 0.5631 |

#### 表 3.2B：测试集（Test）帧级指标（含默认阈值 0.5 与原样迁移的 Val 校准阈值）

| 模型 | Test Loss | `grooming` P / R / F1@0.5 (TP / FP / FN) | `grooming` PR-AUC / ROC-AUC | `rear_climb` P / R / F1@0.5 (TP / FP / FN) | `rear_climb` PR-AUC / ROC-AUC | Macro P / R / F1@0.5 | Macro PR-AUC / ROC-AUC | 迁移 Val 校准阈值下 `groom` F1 / `rear` F1 / **Macro F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tcn`** | 0.41856 | 0.5443 / 0.8635 / 0.6677 (4839 / 4052 / 765) | **0.5384** / **0.9106** | **0.5514** / **0.7431** / **0.6331** (3523 / 2866 / 1218) | **0.6545** / **0.8699** | **0.5478** / **0.8033** / **0.6504** | **0.5965** / **0.8903** | 0.6642 / **0.6373** / **0.6508** |
| **`multiscale_tcn`** | **0.38167** | **0.5478** / **0.8719** / **0.6728** (4886 / 4034 / 718) | 0.5298 / 0.9072 | 0.4554 / 0.5423 / 0.4951 (2571 / 3074 / 2170) | 0.4562 / 0.8200 | 0.5016 / 0.7071 / 0.5840 | 0.4930 / 0.8636 | 0.6597 / 0.5186 / 0.5891 |
| **`bilstm`** | 0.38290 | 0.5124 / 0.6601 / 0.5769 (3699 / 3520 / 1905) | 0.4676 / 0.8786 | 0.5240 / 0.6402 / 0.5763 (3035 / 2757 / 1706) | 0.5736 / 0.8341 | 0.5182 / 0.6501 / 0.5766 | 0.5206 / 0.8563 | 0.6371 / 0.5585 / 0.5978 |
| **`transformer`** | 0.39888 | 0.5046 / 0.7307 / 0.5969 (4095 / 4021 / 1509) | 0.4788 / 0.8820 | 0.3955 / 0.5895 / 0.4734 (2795 / 4272 / 1946) | 0.3638 / 0.8008 | 0.4500 / 0.6601 / 0.5352 | 0.4213 / 0.8414 | 0.5710 / 0.4766 / 0.5238 |

---

### 3.3 片段级（Clip-Level，`max_prob` 与 `mean_prob` 聚合）表现

对测试集全部 **345 个受监督目标鼠-片段**（其中 `grooming` 正例 23 个、负例 322 个；`rear_climb` 正例 70 个、负例 275 个），分别按有效观测帧概率的最大值（`max_prob`）和平均值（`mean_prob`）聚合为片段级得分：

| 模型 | 聚合方式 | `grooming` P / R / F1@0.5 | `grooming` PR-AUC / ROC-AUC | `rear_climb` P / R / F1@0.5 | `rear_climb` PR-AUC / ROC-AUC | Clip Macro P / R / **F1@0.5** | Clip Macro PR-AUC / ROC-AUC | Val 校准阈值下 Clip Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tcn`** | `mean_prob` | 0.5946 / **0.9565** / **0.7333** | **0.6975** / **0.9819** | **0.7260** / **0.7571** / **0.7413** | **0.7776** / **0.9149** | **0.6603** / **0.8568** / **0.7373** | **0.7376** / **0.9484** | **0.7200** |
| **`multiscale_tcn`** | `mean_prob` | 0.5946 / **0.9565** / **0.7333** | 0.6943 / 0.9814 | 0.5833 / 0.5000 / 0.5385 | 0.6039 / 0.8613 | 0.5890 / 0.7283 / 0.6359 | 0.6491 / 0.9213 | 0.6625 |
| **`bilstm`** | `mean_prob` | 0.5758 / 0.8261 / 0.6786 | 0.5635 / 0.9692 | 0.7059 / 0.6857 / 0.6957 | 0.7699 / 0.8892 | 0.6408 / 0.7559 / 0.6871 | 0.6667 / 0.9292 | 0.6738 |
| **`transformer`** | `mean_prob` | **0.6250** / 0.8696 / 0.7273 | 0.6251 / 0.9708 | 0.5833 / 0.6000 / 0.5915 | 0.6759 / 0.8686 | 0.6042 / 0.7348 / 0.6594 | 0.6505 / 0.9197 | 0.6251 |
| **`tcn`** | `max_prob` | 0.3729 / 0.9565 / 0.5366 | **0.5948** / 0.9703 | 0.4248 / **0.9286** / 0.5830 | **0.7018** / **0.8992** | 0.3989 / **0.9425** / 0.5598 | **0.6483** / **0.9348** | **0.6569** |
| **`multiscale_tcn`** | `max_prob` | 0.3833 / **1.0000** / 0.5542 | 0.6034 / **0.9727** | 0.4462 / 0.8286 / 0.5800 | 0.5332 / 0.8385 | 0.4147 / 0.9143 / 0.5671 | 0.5683 / 0.9056 | 0.6060 |
| **`bilstm`** | `max_prob` | **0.4118** / 0.9130 / **0.5676** | 0.5923 / 0.9644 | **0.4621** / 0.8714 / **0.6040** | 0.6733 / 0.8753 | **0.4369** / 0.8922 / **0.5858** | 0.6328 / 0.9198 | 0.6170 |
| **`transformer`** | `max_prob` | 0.3175 / 0.8696 / 0.4651 | 0.5180 / 0.9529 | 0.4088 / 0.8000 / 0.5411 | 0.4882 / 0.8263 | 0.3631 / 0.8348 / 0.5031 | 0.5031 / 0.8896 | 0.5297 |

> [!TIP]
> **片段级聚合策略发现**：在所有 4 个模型上，`mean_prob` 聚合在阈值 0.5 下的 Macro F1（`0.6359 ~ 0.7373`）与 PR-AUC（`0.6491 ~ 0.7376`）均大幅优于 `max_prob` 聚合（Macro F1 `0.5031 ~ 0.5858`）。这是因为 `max_prob` 对长片段中任意单帧的姿态抖动极度敏感（需将阈值校准提升至 `0.755 / 0.77` 才能将 `tcn` 的 `max_prob` Macro F1 提升到 `0.6569`），而 `mean_prob` 天然具备跨时间窗平滑滤波能力。

---

## 4. 测试集负样本行为文件夹误报（False Positive）深度拆解

测试集包含 225 段纯负样本行为片段（对应 252 个受监督目标鼠-片段，共 21,056 个已知负例帧），分布在 8 个有测试样本的负例行为目录中（注：`Group locomotion` 在 `train` 有 10 段、`val` 有 1 段、`test` 为 **0 段**），外加 `Grooming`（23 段，对 `rear_climb` 为 5,604 个负例帧）与 `Rearing`（70 段，对 `grooming` 为 4,741 个负例帧）的跨类负例。

### 4.1 最佳模型（`tcn`）在测试集各来源行为目录上的误报明细（阈值 0.5）

| 来源行为文件夹 | 测试集片段数 | 受监督鼠-片段数 | 监督负例帧数 | `grooming` 帧 FP 数 (帧 FP 率) | `grooming` 片段 FP 率 (`max_prob` / `mean_prob`) | `rear_climb` 帧 FP 数 (帧 FP 率) | `rear_climb` 片段 FP 率 (`max_prob` / `mean_prob`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Moving`** | 16 | 16 | 807 | **0 (0.00%)** | **0.00% / 0.00%** | **1 (0.12%)** | 6.25% / **0.00%** |
| **`Chasing`** | 7 | 14 | 971 | **0 (0.00%)** | **0.00% / 0.00%** | **2 (0.21%)** | 7.14% / **0.00%** |
| **`Approach`**（仅 `Approaching` 鼠） | 42 | 42 | 1,672 | **0 (0.00%)** | **0.00% / 0.00%** | 74 (4.43%) | 9.52% / 2.38% |
| **`Locomotion`** | 28 | 28 | 2,406 | **0 (0.00%)** | **0.00% / 0.00%** | 123 (5.11%) | 28.57% / **0.00%** |
| **`Attack`** | 10 | 20 | 935 | 18 (1.93%) | 20.00% / **0.00%** | 33 (3.53%) | 30.00% / **0.00%** |
| **`Snout-rear_contact`**（仅 `Snout_contacting` 鼠） | 28 | 28 | 1,679 | 48 (2.86%) | 7.14% / **0.00%** | **760 (45.27%)** | **64.29% / 28.57%** |
| **`Static`** | 34 | 34 | 4,164 | **789 (18.95%)** | 26.47% / 14.71% | **452 (10.85%)** | 41.18% / 5.88% |
| **`Snout-head_contact`**（仅 `Snout_contacting` 鼠） | 60 | 70 | 8,422 | **2,722 (32.32%)** | 20.00% / 8.57% | **1,342 (15.93%)** | 44.29% / 12.86% |
| **`Group locomotion`** | 0 | 0 | 0 | N/A（测试集 0 段） | N/A | N/A（测试集 0 段） | N/A |
| **9 类纯负例目录合计** | **225** | **252** | **21,056** | **3,577 (16.99%)** | **11.51% / 4.37%** | **2,787 (13.24%)** | **32.94% / 7.94%** |
| *跨类负例：`Rearing` 目录测 `grooming`* | 70 | 70 | 4,741 | 475 (10.02%) | 11.43% / 5.71% | —（正例目录） | — |
| *跨类负例：`Grooming` 目录测 `rear_climb`* | 23 | 23 | 5,604 | —（正例目录） | — | 79 (1.41%) | 21.74% / **0.00%** |
| **测试集全部负例总计** | **318** | **345** | **25,797 (`groom`) / 26,660 (`rear`)** | **4,052 (15.71%)** | **11.49% / 4.66%** | **2,866 (10.75%)** | **32.00% / 7.27%** |

### 4.2 四模型在各负样本行为目录上的帧级误报率（Frame FP Rate @ 0.5）横向对比

| 来源行为文件夹 (测试集负例帧数) | `tcn` (`groom` / `rear`) | `multiscale_tcn` (`groom` / `rear`) | `bilstm` (`groom` / `rear`) | `transformer` (`groom` / `rear`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Moving`** (807) | **0.00%** / 0.12% | **0.00% / 0.00%** | **0.00% / 0.00%** | **0.00% / 0.00%** |
| **`Chasing`** (971) | **0.00%** / 0.21% | **0.00% / 0.00%** | **0.00% / 0.00%** | **0.00%** / 0.72% |
| **`Approach`** (1,672) | **0.00%** / 4.43% | **0.00%** / **2.39%** | **0.00%** / 7.12% | **0.00%** / 4.31% |
| **`Locomotion`** (2,406) | **0.00%** / 5.11% | **0.00%** / **4.03%** | **0.00%** / 6.44% | **0.00%** / 15.54% |
| **`Attack`** (935) | 1.93% / 3.53% | **0.43%** / **2.89%** | 3.64% / 6.52% | 0.75% / 23.96% |
| **`Snout-rear_contact`** (1,679) | 2.86% / **45.27%** | **1.31%** / 46.46% | 2.08% / 49.73% | 6.91% / 55.69% |
| **`Static`** (4,164) | 18.95% / 10.85% | 21.47% / 4.49% | **8.33%** / 8.91% | 12.68% / **1.08%** |
| **`Snout-head_contact`** (8,422) | 32.32% / 15.93% | 31.35% / 21.61% | **30.43%** / **11.79%** | 33.79% / 29.80% |
| **`Group locomotion`** (0) | N/A | N/A | N/A | N/A |
| *跨类：`Rearing` 测 `grooming`* (4,741) | 10.02% | **10.00%** | 11.41% | 11.05% |
| *跨类：`Grooming` 测 `rear_climb`* (5,604) | **1.41%** | 2.19% | 3.98% | 1.87% |

> [!IMPORTANT]
> **负样本混淆规律总结**：
> 1. **四模型高度一致的混淆瓶颈**：不论是卷积架构（`tcn`, `multiscale_tcn`）、循环架构（`bilstm`）还是注意力架构（`transformer`），`Snout-head_contact` 上的 `grooming` 帧级误报率均在 **30.43% ~ 33.79%** 之间，`Snout-rear_contact` 上的 `rear_climb` 帧级误报率均在 **45.27% ~ 55.69%** 之间。
> 2. **为什么 `Snout-head_contact` 易被误判为 `grooming`，而 `Snout-rear_contact` 易被误判为 `rear_climb`？**
>    - 在俯视 2D 七点骨架（鼻尖、双耳、颈基、双髋、尾基）且特征经过**单鼠自身躯干中心化（`local = (xy - center) / feature_scale`）**后：
>      - 当主动鼠执行 `Snout-head_contact`（鼻对头社交嗅探）或 `Static`（原地静止微动）时，`center_speed` 接近 0，鼻尖与双耳相对于颈基-尾基中点蜷缩并伴随细微摆动，其单鼠局部几何形态与原地低头理毛（`grooming`）几乎重合。
>      - 当主动鼠执行 `Snout-rear_contact`（鼻对尾/臀部嗅探）时，主动鼠往往停下并向前上方伸长颈部与鼻尖去接触前鼠尾部，躯干长度（`torso`）与头部前伸比例与原地站立/抬头攀爬（`rear_climb`）高度相似。
>    - 因为输入特征完全不包含**目标鼠与邻近鼠之间的最小关键点距离**及**目标鼠与笼壁的相对位置**，任何纯单鼠局部姿态分类器都无法仅凭自身 7 个关键点区分“自己原地抬头/低头”与“贴着同伴头部/尾部嗅探”。

---

## 5. 测试集分录制会话（Per-Session）表现拆解

测试集的 3 个独立录制会话在行为类别分布上存在显著差异，直接影响了各会话的 Precision 与 F1：

| 测试集会话 (`session_id`) | 片段数 (鼠-片段数) | 片段来源分布 | 正例帧数 (`groom` / `rear`) | 负例帧数 (`groom` / `rear`) | 模型 | `grooming` P / R / F1@0.5 (PR-AUC / ROC-AUC) | `rear_climb` P / R / F1@0.5 (PR-AUC / ROC-AUC) | Frame Macro F1@0.5 (PR-AUC / ROC-AUC) | Clip (`mean_prob`) Macro F1@0.5 (PR-AUC) |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`WIN_20260920_10_31_19_Pro`** | 93 (93) | `Rearing`:47, `Static`:20, `Grooming`:17, `Approach`:8, `Snout-rear`:1 | 5,208 / 3,234 | 6,405 / 8,379 | **`tcn`** | 0.8174 / 0.8744 / 0.8450 (0.8787 / 0.9289) | 0.8877 / **0.8043** / **0.8439** (**0.8954** / **0.9148**) | **0.8445** (**0.8870** / **0.9218**) | 0.8632 (0.9417) |
| | | | | | `multiscale_tcn` | 0.8061 / **0.8911** / **0.8465** (0.8591 / 0.9176) | 0.8955 / 0.6017 / 0.7198 (0.8538 / 0.8980) | 0.7832 (0.8565 / 0.9078) | 0.7803 (0.9373) |
| | | | | | `bilstm` | 0.8626 / 0.6897 / 0.7665 (0.8370 / 0.9072) | 0.8524 / 0.7001 / 0.7688 (0.8411 / 0.8838) | 0.7676 (0.8390 / 0.8955) | **0.9008** (0.9163) |
| | | | | | `transformer` | **0.8643** / 0.7556 / 0.8063 (**0.8594** / 0.9138) | **0.9020** / 0.6116 / 0.7289 (0.8571 / 0.9004) | 0.7676 (0.8583 / 0.9071) | 0.8568 (**0.9463**) |
| **`WIN_20260919_09_37_00_Pro`** | 69 (69) | `Rearing`:20, `Moving`:16, `Snout-rear`:8, `Static`:8, `Approach`:7, `Snout-head`:7, `Grooming`:3 | 229 / 1,365 | 3,593 / 2,457 | **`tcn`** | **0.3706** / **0.5939** / **0.4564** (**0.3271** / **0.9418**) | **0.7781** / **0.6755** / **0.7231** (**0.8120** / 0.8735) | **0.5898** (**0.5695** / **0.9077**) | **0.6641** (**0.6248**) |
| | | | | | `multiscale_tcn` | 0.3315 / 0.5284 / 0.4074 (0.2992 / 0.9340) | 0.7353 / 0.4579 / 0.5643 (0.7037 / 0.8214) | 0.4859 (0.5015 / 0.8777) | 0.5081 (0.5299) |
| | | | | | `bilstm` | 0.1412 / 0.2096 / 0.1687 (0.2033 / 0.8910) | 0.7322 / 0.5648 / 0.6377 (0.7407 / 0.8124) | 0.4032 (0.4720 / 0.8517) | 0.4583 (0.5327) |
| | | | | | `transformer` | 0.2901 / 0.5371 / 0.3767 (0.2593 / 0.9157) | 0.7759 / 0.5985 / 0.6758 (0.7993 / **0.8804**) | 0.5262 (0.5293 / 0.8980) | 0.5743 (0.6004) |
| **`WIN_20260822_14_13_59_Pro`** | 156 (183) | `Snout-head`:53, `Locomotion`:28, `Approach`:27, `Snout-rear`:19, `Attack`:10, `Chasing`:7, `Static`:6, `Grooming`:3, `Rearing`:3 | 167 / 142 | 15,799 / 15,824 | **`tcn`** | **0.0505** / **0.8922** / **0.0955** (**0.0317** / **0.8484**) | 0.0000 / 0.0000 / 0.0000 (**0.0069** / **0.4145**) | **0.0478** (**0.0193** / **0.6315**) | 0.2308 (**0.1622**) |
| | | | | | `multiscale_tcn` | 0.0443 / 0.7425 / 0.0836 (0.0305 / 0.8403) | 0.0000 / 0.0000 / 0.0000 (0.0068 / 0.3865) | 0.0418 (0.0186 / 0.6134) | **0.2500** (0.1297) |
| | | | | | `bilstm` | 0.0217 / 0.3533 / 0.0409 (0.0253 / 0.8117) | 0.0000 / 0.0000 / 0.0000 (0.0066 / 0.3734) | 0.0205 (0.0159 / 0.5925) | 0.0833 (0.1162) |
| | | | | | `transformer` | 0.0118 / 0.2216 / 0.0224 (0.0186 / 0.7428) | 0.0000 / 0.0000 / 0.0000 (0.0064 / 0.3587) | 0.0112 (0.0125 / 0.5508) | 0.0909 (0.0872) |

- **分会话诊断**：
  1. 在常规行为会话 `WIN_20260920_10_31_19_Pro`（11,613 监督帧）上，`tcn` 的 `grooming` 与 `rear_climb` 帧级 F1 均达到 **0.844~0.845**，PR-AUC 均接近 **0.89**。
  2. 在 `WIN_20260822_14_13_59_Pro`（15,966 监督帧）中，96.2% 的片段（150/156 段）是社交接触、攻击与位移负样本（仅 `Snout-head_contact` 和 `Snout-rear_contact` 就占 72 段 / 8,900+ 帧），而正例极度稀疏（`Grooming` 仅 3 段共 167 帧，占 `1.05%`；`Rearing` 仅 3 段共 142 帧，占 `0.89%`）。对于 `grooming`，`tcn` 实际上检出了 167 个正例帧中的 **149 帧（Recall = 89.22%，ROC-AUC = 0.8484）**，但因 53 段 `Snout-head_contact` 产生大量假阳性，在 `1.05%` 极低先验下 Precision 被稀释至 `5.05%`。而该会话中仅有的 3 段 DS2 `Rearing` 短片段（41~52 帧）预测概率均低于 0.30（见第 6 节 Top-5 FN 诊断），导致该会话 `rear_climb` TP=0。

---

## 6. 最佳模型（Plain TCN）Top-5 FP 与 Top-5 FN 错误样本诊断

完整数据记录于 [reports/individual_benchmark_summary.json](file:///f:/deeplearn%20mouse/reports/individual_benchmark_summary.json) 的 `top_5_fp_and_fn_test_clips.by_model.tcn`（同时亦收录了 `multiscale_tcn` 的 Top-5 FP/FN）。以下列出最佳综合模型 `tcn` 在测试集上的 Top-5 假阳性（FP）与 Top-5 假阴性（FN）片段。

### 6.1 `grooming` 类别 Top-5 FP 与 Top-5 FN 测试集片段（模型：`tcn`）

#### 表 6.1A：`grooming` Top-5 假阳性片段（按误报帧数 `fp_frames` 排序）

| 排名 | `sample_id` | 会话 (`session_id`) | 源行为 (`source_behavior`) | `mouse_id` | 片段总长 (`T`) | 缺失观测率 | 负例帧数 | FP 帧数 (FP 率) | `mean_prob` | `max_prob` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `DS2__Snout-head_contact__ee731ccfa6c5c80022eacce7` | `WIN_20260822_14_13_59_Pro` | `Snout-head_contact` | 965 | 881 | 1.25% (11/881) | 870 | **852 (97.93%)** | 0.8774 | 0.9998 |
| 2 | `DS2__Snout-head_contact__ee731ccfa6c5c80022eacce7` | `WIN_20260822_14_13_59_Pro` | `Snout-head_contact` | 611 | 881 | 16.69% (147/881) | 734 | **574 (78.20%)** | 0.7838 | 0.9998 |
| 3 | `DS2__Snout-head_contact__e6fb18d95fda3da4c30463a4` | `WIN_20260822_14_13_59_Pro` | `Snout-head_contact` | 3 | 415 | 0.48% (2/415) | 413 | **413 (100.00%)** | 0.9959 | 1.0000 |
| 4 | `DS2__Snout-head_contact__e6fb18d95fda3da4c30463a4` | `WIN_20260822_14_13_59_Pro` | `Snout-head_contact` | 248 | 415 | 2.17% (9/415) | 406 | **335 (82.51%)** | 0.7286 | 0.9918 |
| 5 | `DS1__Static__Static_WIN_20260920_10_31_19_Pro_part004_001808-002290` | `WIN_20260920_10_31_19_Pro` | `Static` | 6 | 483 | 1.24% (6/483) | 477 | **312 (65.41%)** | 0.5975 | 0.9612 |

*(注：若按负样本片段最高 `mean_prob` 排序，前 5 名分别为：`DS2__Snout-head_contact__e6fb18d95fda3da4c30463a4` [mouse 3, `mean_prob=0.9959`, T=415, missing=0.48%]、`DS2__Snout-head_contact__ee731ccfa6c5c80022eacce7` [mouse 965, `mean_prob=0.8774`, T=881, missing=1.25%]、`DS1__Rearing__Rearing_WIN_20260920_10_31_19_Pro_part004_002483-002783` [mouse 6, `mean_prob=0.8712`, T=301, missing=1.00%]、`DS1__Rearing__Rearing_WIN_20260919_09_37_00_Pro_part002_010505-010594` [mouse 1203, `mean_prob=0.8579`, T=90, missing=0.00%]、`DS2__Snout-head_contact__ee731ccfa6c5c80022eacce7` [mouse 611, `mean_prob=0.7838`, T=881, missing=16.69%]。)*

#### 表 6.1B：`grooming` Top-5 假阴性片段（涵盖按漏报帧数 `fn_frames` 与按最低 `mean_prob` 排序）

| 排序维度与排名 | `sample_id` | 会话 (`session_id`) | 源行为 | `mouse_id` | 片段总长 (`T`) | 缺失观测率 | 正例帧数 | TP / FN 帧数 (FN 率) | `mean_prob` | `max_prob` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 按 FN 帧数 #1 | `DS1__Grooming__Grooming_WIN_20260920_10_31_19_Pro_part004_000351-001594` | `WIN_20260920_10_31_19_Pro` | `Grooming` | 62 | 1,244 | 0.64% (8/1244) | 1,236 | 933 / **303 (24.51%)** | 0.7177 | 0.9929 |
| 按 FN 帧数 #2 | `DS1__Grooming__Grooming_WIN_20260920_10_31_19_Pro_part001_000081-000797` | `WIN_20260920_10_31_19_Pro` | `Grooming` | 9 | 717 | 0.14% (1/717) | 716 | 539 / **177 (24.72%)** | 0.7522 | 0.9999 |
| 按 FN 帧数 #3 / 最低概率 #1 | `DS1__Grooming__Grooming_WIN_20260919_09_37_00_Pro_part002_007352-007410` | `WIN_20260919_09_37_00_Pro` | `Grooming` | 770 | 59 | 0.00% (0/59) | 59 | 0 / **59 (100.00%)** | **0.3243** | 0.4927 |
| 按 FN 帧数 #4 | `DS1__Grooming__Grooming_WIN_20260920_10_31_19_Pro_part004_000895-001464` | `WIN_20260920_10_31_19_Pro` | `Grooming` | 62 | 570 | 0.00% (0/570) | 570 | 517 / **53 (9.30%)** | 0.8394 | 0.9929 |
| 按 FN 帧数 #5 | `DS1__Grooming__Grooming_WIN_20260920_10_31_19_Pro_part004_002620-003152` | `WIN_20260920_10_31_19_Pro` | `Grooming` | 6 | 533 | 1.13% (6/533) | 527 | 494 / **33 (6.26%)** | 0.8636 | 0.9992 |
| 最低概率 #2 | `DS1__Grooming__Grooming_WIN_20260919_09_37_00_Pro_part002_017060-017131` | `WIN_20260919_09_37_00_Pro` | `Grooming` | 1817 | 72 | 0.00% (0/72) | 72 | 55 / **17 (23.61%)** | **0.5827** | 0.8348 |
| 最低概率 #3 | `DS2__Grooming__54b148d387af73f785b96a2b` | `WIN_20260822_14_13_59_Pro` | `Grooming` | 219 | 88 | 0.00% (0/88) | 88 | 70 / **18 (20.45%)** | **0.6053** | 0.8393 |

---

### 6.2 `rear_climb` 类别 Top-5 FP 与 Top-5 FN 测试集片段（模型：`tcn`）

#### 表 6.2A：`rear_climb` Top-5 假阳性片段（按误报帧数 `fp_frames` 排序）

| 排名 | `sample_id` | 会话 (`session_id`) | 源行为 (`source_behavior`) | `mouse_id` | 片段总长 (`T`) | 缺失观测率 | 负例帧数 | FP 帧数 (FP 率) | `mean_prob` | `max_prob` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `DS2__Snout-rear_contact__9236d1798fd92060d75e0d77` | `WIN_20260822_14_13_59_Pro` | `Snout-rear_contact` | 928 | 671 | 1.94% (13/671) | 658 | **360 (54.71%)** | 0.5150 | 0.9903 |
| 2 | `DS2__Snout-head_contact__af2b58694b0139f79e756bb1` | `WIN_20260822_14_13_59_Pro` | `Snout-head_contact` | 263 | 660 | 3.18% (21/660) | 639 | **166 (25.98%)** | 0.2835 | 0.9964 |
| 3 | `DS2__Snout-head_contact__e1c9e74196c53e8ae08bfcfa` | `WIN_20260822_14_13_59_Pro` | `Snout-head_contact` | 761 | 732 | 17.49% (128/732) | 604 | **129 (21.36%)** | 0.3516 | 0.9663 |
| 4 | `DS2__Static__cd009b28338583469a409b35` | `WIN_20260822_14_13_59_Pro` | `Static` | 4098 | 284 | 0.00% (0/284) | 284 | **125 (44.01%)** | 0.4625 | 0.8868 |
| 5 | `DS2__Snout-head_contact__5f0d3e4330457cb4800bac21` | `WIN_20260822_14_13_59_Pro` | `Snout-head_contact` | 388 | 206 | 1.46% (3/206) | 203 | **123 (60.59%)** | 0.5961 | 0.9702 |

*(注：若按负样本片段最高 `mean_prob` 排序，前 5 名分别为：`DS2__Snout-head_contact__2eca0e593875f115aaabbbd3` [mouse 1970, `mean_prob=0.9795`, `max_prob=0.9972`, T=44, missing=0.00%, FP=44/44]、`DS2__Snout-head_contact__f9b890e460c7728fd33d2615` [mouse 632, `mean_prob=0.9575`, `max_prob=0.9924`, T=103, missing=0.00%, FP=103/103]、`DS1__Snout-rear_contact__Snout-rear_contact_WIN_20260920_10_31_19_Pro_part001_006649-006692` [mouse 647, `mean_prob=0.8744`, `max_prob=0.9616`, T=44, missing=0.00%, FP=44/44]、`DS2__Snout-head_contact__d2231d4addeb9f91d126c148` [mouse 1168, `mean_prob=0.8608`, `max_prob=0.9542`, T=81, missing=0.00%, FP=81/81]、`DS1__Approach__Approach_WIN_20260919_09_37_00_Pro_part002_017691-017742` [mouse 2036, `mean_prob=0.7931`, `max_prob=0.9402`, T=52, missing=0.00%, FP=49/52]。)*

#### 表 6.2B：`rear_climb` Top-5 假阴性片段（涵盖按漏报帧数 `fn_frames` 与按最低 `mean_prob` 排序）

| 排序维度与排名 | `sample_id` | 会话 (`session_id`) | 源行为 | `mouse_id` | 片段总长 (`T`) | 缺失观测率 | 正例帧数 | TP / FN 帧数 (FN 率) | `mean_prob` | `max_prob` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 按 FN 帧数 #1 / 最低概率 #3 | `DS1__Rearing__Rearing_WIN_20260920_10_31_19_Pro_part004_002483-002783` | `WIN_20260920_10_31_19_Pro` | `Rearing` | 6 | 301 | 1.00% (3/301) | 298 | 0 / **298 (100.00%)** | **0.0360** | 0.3523 |
| 按 FN 帧数 #2 / 最低概率 #5 | `DS1__Rearing__Rearing_WIN_20260919_09_37_00_Pro_part002_010505-010594` | `WIN_20260919_09_37_00_Pro` | `Rearing` | 1203 | 90 | 0.00% (0/90) | 90 | 3 / **87 (96.67%)** | **0.0836** | 0.8738 |
| 按 FN 帧数 #3 | `DS1__Rearing__Rearing_WIN_20260919_09_37_00_Pro_part002_015579-015678` | `WIN_20260919_09_37_00_Pro` | `Rearing` | 1590 | 100 | 1.00% (1/100) | 99 | 29 / **70 (70.71%)** | 0.3741 | 0.7711 |
| 按 FN 帧数 #4 / 最低概率 #1 | `DS2__Rearing__ab2a15efd40fca1784a435fd` | `WIN_20260822_14_13_59_Pro` | `Rearing` | 1283 | 52 | 0.00% (0/52) | 52 | 0 / **52 (100.00%)** | **0.0133** | 0.0848 |
| 按 FN 帧数 #5 | `DS1__Rearing__Rearing_WIN_20260919_09_37_00_Pro_part002_000002-000112` | `WIN_20260919_09_37_00_Pro` | `Rearing` | 5 | 111 | 0.00% (0/111) | 111 | 60 / **51 (45.95%)** | 0.4828 | 0.8354 |
| 最低概率 #2 | `DS2__Rearing__10ac7ed3065ce5f954071f06` | `WIN_20260822_14_13_59_Pro` | `Rearing` | 116 | 49 | 0.00% (0/49) | 49 | 0 / **49 (100.00%)** | **0.0204** | 0.0388 |
| 最低概率 #4 | `DS1__Rearing__Rearing_WIN_20260920_10_31_19_Pro_part001_012783-012810` | `WIN_20260920_10_31_19_Pro` | `Rearing` | 1106 | 28 | 0.00% (0/28) | 28 | 0 / **28 (100.00%)** | **0.0525** | 0.0897 |

### 6.3 错误样本模式诊断

1. **`grooming` 假阴性主要是超长片段的间歇过渡帧**：`tcn` 在测试集 23 个 `Grooming` 片段中**成功检出了 22 个片段（Clip Recall = 95.65%）**，唯一整段漏检的是 59 帧短片段 `DS1__Grooming__..._007352-007410`（`max_prob = 0.4927`，距离 0.5 阈值仅差 `0.0073`！）。按 FN 帧数排名前两位的 `000351-001594`（1,244 帧）与 `000081-000797`（717 帧）本身 `mean_prob` 高达 `0.7177` 和 `0.7522`，其 FN 帧主要来自长时程理毛中间短暂停顿与起止边界帧。
2. **`rear_climb` 与 `grooming` 的偶发姿态交叉**：例如 `DS1__Rearing__Rearing_WIN_20260920_10_31_19_Pro_part004_002483-002783`（mouse 6，301 帧）与 `DS1__Rearing__Rearing_WIN_20260919_09_37_00_Pro_part002_010505-010594`（mouse 1203，90 帧）同时出现在 `rear_climb` 的 Top-5 FN 和 `grooming` 的 Top-5 FP 中（模型将这两段蜷缩式站立判成了高概率 `grooming`）。原因在于当鼠面向镜头正上方直立或贴壁半蹲直立时，俯视 2D 投影下鼻尖与颈基距离极短、躯干投影坍缩，与低头理毛的俯视投影高度相似。

---

## 7. 下一步建议：个体模型增强与群体行为（Group Behaviors）建模路线图

### 7.1 个体行为模型（`grooming` & `rear_climb`）精准度提升方案

1. **引入最近邻鼠相对距离特征（消除 `Snout-head/rear_contact` 假阳性）**：
   - 在 53 维单鼠特征基础上，增加 4~6 维轻量级场景交互特征：目标鼠 `nose` 到场内最近其他鼠 `nose / base_of_neck / base_of_tail` 的归一化距离及相对接近速度。由于 `Snout-head_contact` 和 `Snout-rear_contact` 必然伴随双鼠关键点间距趋近于 0，而独立 `grooming / rear_climb` 通常无特定鼻-鼻/鼻-尾接触，该特征可直接消除测试集 70% 以上的假阳性。
2. **引入竞技场/画面边缘距离特征（区分扶壁 `rear_climb` 与原地 `grooming`）**：
   - 大多数攀爬/扶壁站立（`rear_climb`）发生在笼具四壁边缘，保留 `nose` 与 `box_center` 到画面/竞技场四边的最小归一化距离，可有效解决俯视投影下“贴壁直立躯干缩短”与“原地低头理毛”之间的跨类混淆。

### 7.2 群体行为（`aggregation`, `huddle`, `dispersion`, `synchrony`）下一阶段建模路线图

当前代码库已内置基于集合预测（Hungarian 匹配）的群体行为模型 `GroupBehaviorModel`（`skeletr_mouse_base` 与带相对几何注意力偏置的 `skeletr_mouse_relative`，见 [mouse_behavior/models/group.py](file:///f:/deeplearn%20mouse/mouse_behavior/models/group.py) 与 [mouse_behavior/losses.py](file:///f:/deeplearn%20mouse/mouse_behavior/losses.py)）。结合本次数据集审计，推进群体行为训练需完成以下三步：

1. **建立四类群体行为的映射与补齐 `synchrony` 标注**：
   - 当前 DS1+DS2 中，`audit_only` 已包含丰富的三类群体行为片段：
     - `Huddling`（74 段）$\rightarrow$ `huddle`（扎堆）
     - `Dispersal`（35 段）$\rightarrow$ `dispersion`（散开）
     - `Social clustering`（19 段，及候选 `Together` 35 段）$\rightarrow$ `aggregation`（社会聚集）
   - 此外 `Group locomotion`（共 11 段：train 10 段、val 1 段）在概念上对应群体协同移动，但其原始标注字符串 `"Group locomotion"` 尚未在 [mouse_behavior/data.py](file:///f:/deeplearn%20mouse/mouse_behavior/data.py) 的 `_ALIASES` 中映射至 `"synchrony"`（当前 `_ALIASES` 仅映射了 `"synchrony"`, `"social synchrony"`, `"社会同步"`），且 `test` 划分中尚无 `Group locomotion` 样本。需先明确 `Group locomotion` 是否作为 `synchrony` 正例并补充测试集样本，确保 [mouse_behavior/engine.py](file:///f:/deeplearn%20mouse/mouse_behavior/engine.py) `preflight()` 中四类群体行为均满足 `group_positive > 0` 且 `group_negative > 0`。
2. **构造满足中心帧监督（`anchor_frame`）与完备标注（`complete_group_annotation=True`）的窗口清单**：
   - `GroupBehaviorModel` 采用窗口中心帧（`anchor_frame = (T - 1) // 2`）监督，且要求每个正例群组满足 `len(mouse_ids) >= 3` 且所有成员在窗口内至少有 1 帧有效姿态。
   - 同时，`preflight(training=True)` 与 `group_set_loss` 要求必须包含 `complete_group_annotation = True` 的穷尽复核窗口（包含无群组出现的空群组负例窗口，以及当前时刻所有群组和四类行为均已完整标注的正例窗口），才能对未匹配 Query 监督 `presence = 0` 并在 `evaluate` 中计算 `group_membership_aware_metrics`（Jaccard $\ge 0.5$）。
3. **对比 `skeletr_mouse_base` 与 `skeletr_mouse_relative`**：
   - 在固定 61 帧中心对齐窗口与会话零泄漏划分下，使用 [configs/skeletr_mouse_base.json](file:///f:/deeplearn%20mouse/configs/skeletr_mouse_base.json) 与 [configs/skeletr_mouse_relative.json](file:///f:/deeplearn%20mouse/configs/skeletr_mouse_relative.json) 进行对照实验，量化显式多鼠相对几何注意力偏置（`relative_geometry=True`）对成员集合 Jaccard 匹配率与四类群体行为 F1 的增益。
