# 鼠行为识别（理毛 Grooming & 站立／攀爬 Rearing）2,745 条全量扩充数据集训练与评估报告

- 生成时间：2026-12-06
- 本地数据目录：`F:\总数据集`（共 2,745 条片段，约 5.490 GB，涵盖 A 147 + B 605 + C 764 + D 1,229）
- 本地清单与审计：`manifests/individual_total_2745_local.json`、`manifests/individual_total_2745_colab.json`、`reports/dataset_total_2745_split_audit.json`
- 模型权重目录：`runs/individual_total_2745/{tcn,multiscale_tcn,bilstm,transformer}/best.pt`
- 汇总指标文件：`reports/individual_total_2745_summary.json`

---

## 一、云端训练链路与算力回溯

1. **Google Drive 中转目录**：`mouse_behavior_total_dataset_2745`（Folder ID: `14k8tz6IzObI0-whfBWUi2MY5ZRvJytKO`）
   - 为适应本地上行带宽（实测约 133 KB/s），在不丢失任何关键点、时间轴与掩码信息的前提下，提前在本地构建并上传了无损姿态特征缓存 `dataset_cache_80_20.pt.gz`（24,510,483 字节，Drive ID: `1IHE7xKhQkQpAymrKLWGi4bMHm8AGkVhK`）与完整代码包 `mouse_behavior_code_bundle.zip`（120,119 字节，Drive ID: `1K8m5NUkCIvsPghOp3gGR3wlpYSVg_VZi`），5.490 GB 原始视频保留在本地 `F:\总数据集`（只读未改动）。
   - 训练与评估完成后，已将全套训练评估包 `runs_individual_total_2745.zip`（1,463,151 字节）及本报告同步至同一 Drive 目录。
2. **Google Colab GPU 环境**：
   - 用户首选 `gpu_l4` 时平台返回 `Precondition check failed.`，按预案降级启用 **`gpu_t4`（NVIDIA Tesla T4）** 完成全部 4 个模型训练与统一评估（Python 3.13.16，PyTorch 2.14.1+cu130，CUDA 可用）。
   - 全部分数通过 `scripts/colab_eval_suite.py` 在 Tesla T4 上统一计算，并与官方 `eval_val.json` 逐项交叉核验：`official_cross_check_exact: True`（4/4 全部一致）。
   - 下载完成后已立即释放 Colab 运行时，并经 `colab_list` 确认无任何残留活跃实例（`cachedRuntime: null`）。
3. **代码与测试前置修复**：
   - 排查 Source A 数据时发现 36/147 条样本的关键点列表内含 `None` 项，已在 `mouse_behavior/data.py` 的 `load_clip` 中统一归一化为 `[NaN, NaN, 0.0]` 并掩码处理，新增回归测试 `tests/test_perf_compat.py::test_load_clip_handles_none_keypoints`，本地 `D:\Anaconda3\envs\pytorch\python.exe -m pytest -q` 全量 **131 项测试全部通过**。

---

## 二、80 / 20 零泄漏划分与数据审计

来自 `reports/dataset_total_2745_split_audit.json` 的统计结果如下：

- **总体规模**：2,745 条目录片段（A: 147, B: 605, C: 764, D: 1,229），经个体角色过滤后 **2,410 条进入训练／验证（Train 1,797 + Val 613，约 74.6% / 25.4% 按 session 隔离的 ~80/20 划分）**，**335 条归为 `audit_only`**，丢弃率 **0/2,410（0.0%）**。
- **零泄漏校验（`zero_leakage_verified: true`）**：Train（11 个 session，25 个原始视频）与 Val（4 个 session：`WIN_20260822_18_53_17_Pro`、`WIN_20260920_10_31_19_Pro`、`large_arena_2`、`session_20261110_155543_239`，7 个原始视频）之间的 `session_id` 和 `source_video` 重叠均为空集 `[]`。

| 划分 | 片段数 | 帧数（目录/监督） | 分辨率分布（1280×1024 / 1920×1080） | 来源分布（A / B / C / D） | `grooming` 正/负帧 | `rear_climb` 正/负帧 |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **Train** | 1,797 | 158,168 | 695 / 1,102 | 124 / 361 / 617 / 695 | 30,596 / 133,756 | 50,975 / 113,377 |
| **Val** | 613 | 41,879（监督 43,129） | 408 / 205 | 11 / 101 / 93 / 408 | 7,261 / 35,868 | 10,695 / 32,434 |
| **audit_only** | 335 | — | 126 / 209 | 12 / 143 / 54 / 126 | — | — |

- **`audit_only` 335 条明细**：空间/群体类行为（不参与个体理毛/站立监督）`Together` 108、`Huddling` 80、`Social clustering` 73、`Dispersal` 40、`Isolation` 28，以及轨迹/方向未解析样本 `direction_unresolved` 5、`missing_snout_contacting_track_ids` 1。
- **Train 行为分布（1,797 条）**：`Rearing` 506、`Moving` 336、`Approach` 246、`Snout-head_contact` 182、`Static` 159、`Grooming` 139、`Snout-rear_contact` 106、`Attack` 83、`Chasing` 30、`Group locomotion` 10。
- **Val 行为分布（613 条）**：`Rearing` 187、`Moving` 159、`Static` 85、`Approach` 84、`Grooming` 33、`Snout-head_contact` 29、`Snout-rear_contact` 28、`Attack` 4、`Chasing` 2、`Group locomotion` 2。

---

## 三、四模型统一超参与验证集核心指标对比

全部 4 个模型共用一致训练超参（`seed=42`, `batch_size=16`, `epochs=80`, `patience=15`, `threshold=0.5`, `optimizer=AdamW(lr=1e-3, wd=1e-4)`, `context_frames=61`, 53 维统一个体姿态特征）。

### 3.1 帧级指标（默认阈值 0.50 与验证集校准阈值）

| 模型 | 参数量 | Best / Done Epoch | Val Loss | Macro P (`@0.5`) | Macro R (`@0.5`) | **Macro F1 (`@0.5`)** | **PR-AUC** | ROC-AUC | Grooming F1 (`P / R`) | Rear/Climb F1 (`P / R`) | Val 校准阈值 (`G / R`) | **校准 Macro F1** |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| **`multiscale_tcn`** | 100,674 | 37 / 52 | **0.28872** | 0.6890 | **0.7592** | **0.7220** | 0.7341 | 0.9258 | 0.7354 (`0.6865 / 0.7918`) | **0.7086** (`0.6916 / 0.7266`) | `0.690 / 0.385` | 0.7311 |
| **`tcn`** | 100,290 | 36 / 51 | 0.28890 | **0.7816** | 0.6595 | 0.7144 | **0.7864** | **0.9356** | **0.7414** (`0.7802 / 0.7062`) | 0.6875 (`0.7830 / 0.6127`) | `0.240 / 0.225` | **0.7351** |
| **`bilstm`** | 95,810 | 23 / 38 | 0.29685 | 0.6591 | 0.6905 | 0.6709 | 0.7019 | 0.9100 | 0.7102 (`0.6510 / 0.7812`) | 0.6317 (`0.6672 / 0.5999`) | `0.620 / 0.285` | 0.6946 |
| **`transformer`** | 70,658 | 39 / 54 | 0.30700 | 0.7141 | 0.6344 | 0.6673 | 0.7415 | 0.9054 | 0.7192 (`0.7064 / 0.7324`) | 0.6154 (`0.7217 / 0.5364`) | `0.475 / 0.210` | 0.6926 |

### 3.2 片段级（Clip）指标与系统开销（Tesla T4）

| 模型 | Clip `mean_prob` Macro F1 (`G / R`) | Clip `max_prob` Macro F1 (`G / R`) | 训练总耗时 | 训练峰值显存 | 单片段推理耗时 | 推理峰值显存 | `official_cross_check_exact` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **`multiscale_tcn`** | **0.6876** (`0.6341 / 0.7411`) | 0.6231 (`0.5546 / 0.6915`) | 738.32 s | 6,536.7 MB | **0.677 ms** | 68.5 MB | `True` |
| **`tcn`** | 0.6634 (`0.6269 / 0.7000`) | **0.6759** (`0.6250 / 0.7269`) | 603.17 s | 3,633.5 MB | 0.709 ms | **41.3 MB** | `True` |
| **`bilstm`** | 0.6458 (`0.6173 / 0.6744`) | 0.6338 (`0.5849 / 0.6827`) | **532.54 s** | **1,410.3 MB** | 1.326 ms | 285.7 MB | `True` |
| **`transformer`** | 0.6515 (`0.6667 / 0.6364`) | 0.6088 (`0.5310 / 0.6866`) | 753.13 s | 2,394.8 MB | 1.618 ms | 257.6 MB | `True` |

### 3.3 选型结论：`multiscale_tcn` vs `tcn` 的权衡

- **默认开箱首选 `multiscale_tcn`**：在默认 `0.5` 阈值下取得最高的 **帧级 Macro F1（0.7220）**、**片段 `mean_prob` Macro F1（0.6876）**、最低 **Val Loss（0.28872）** 以及最快推理速度（0.677 ms/clip），其多尺度特征融合对持续姿态（尤其是 `rear_climb` 召回 0.7266 vs TCN 0.6127）更有优势。
- **高精度／阈值敏感场景可优先选用 `tcn`**：`tcn` 的全局排序能力显著更强（**PR-AUC 0.7864 vs 0.7341**，**ROC-AUC 0.9356 vs 0.9258**），在默认 0.5 下精确率最高（0.7816），各类非目标行为误报更低，经阈值校准后可达最高 **Macro F1 0.7351**，且训练显存仅 3.63 GB。

---

## 四、扩充前后（1,369 条 vs 2,745 条）趋势对照

> 注：前序 1,369 条基准（`reports/individual_benchmark_summary.json`）采用 Train/Val/Test 三划分（Val 140 条），本轮 2,745 条采用 80/20 session 隔离（Val 613 条，且包含更严苛的 `1280×1024` 与跨场馆样本），因此二者属于**方向性对照**而非同测试集绝对对比。

| 模型 | 前序 Val Frame Macro F1 (1,369) | 本轮 Val Frame Macro F1 (2,745) | Val Macro F1 变化 | 前序 Val PR-AUC -> 本轮 PR-AUC |
| :--- | ---: | ---: | ---: | :---: |
| **`multiscale_tcn`** | 0.6056 | **0.7220** | **+0.1164** | 0.6514 -> 0.7341 |
| **`tcn`** | 0.6423 | **0.7144** | **+0.0721** | 0.6607 -> **0.7864** |
| **`bilstm`** | 0.5881 | **0.6709** | **+0.0828** | 0.5977 -> 0.7019 |
| **`transformer`** | 0.5491 | **0.6673** | **+0.1182** | 0.5352 -> 0.7415 |

扩充数据与全负例行为覆盖后，四个模型在更大、更多样化的 session 隔离验证集上均获得 **+0.072 至 +0.118** 的大幅跃升，`multiscale_tcn` 与 `transformer` 在多尺度与长程数据增多的情况下提升最为显著。

---

## 五、分场景（Session / 分辨率）、负例误报与典型错例分析

### 5.1 分 Session 与跨分辨率表现（`@0.5`）

| Validation Session | 分辨率 | 监督小鼠片段数 | `groom` / `rear` 正样本帧数 | `multiscale_tcn` Frame Macro F1 (`G / R`) | `tcn` Frame Macro F1 (`G / R`) |
| :--- | :---: | ---: | :---: | :---: | :---: |
| `WIN_20260920_10_31_19_Pro` | `1920×1080` | 93 | 5,208 / 3,234 | **0.8579** (`0.8674 / 0.8484`) | **0.8497** (`0.8726 / 0.8268`) |
| `session_20261110_155543_239` | `1280×1024` | 411 | 279 / 7,314 | 0.4874 (`0.2662 / 0.7086`) | 0.4046 (`0.1524 / 0.6568`) |
| `large_arena_2` | `1920×1080` | 74 | 976 / 77 | 0.2400 (`0.4801 / 0.0000`) | 0.2231 (`0.4462 / 0.0000`) |
| `WIN_20260822_18_53_17_Pro` | `1920×1080` | 49 | 798 / 70 | 0.2549 (`0.2451 / 0.2647`) | 0.3421 (`0.1726 / 0.5116`) |

**关键发现**：
1. 在正负样本充足的主录制 `WIN_20260920_10_31_19_Pro` 上，两个模型帧级 Macro F1 均达 **0.85~0.86**，证明网络结构与 53 维姿态特征本身具有很强判别力。
2. 在新增 `1280×1024` 视角 `session_20261110_155543_239` 中，`rear_climb` 达到 F1 `0.7086`（`multiscale_tcn`），但该 session 仅有 **5 条 / 279 帧** `grooming` 正样本，极少样本量放大了误报惩罚。
3. `large_arena_2` 仅有 1 条（77 帧）`rear_climb`、大场地缩放视角差异及较低相机占比，导致跨场景泛化仍偏弱。

### 5.2 非目标行为误报拆解（`@0.5`）

| 源行为目录 (`source_behavior`) | Val 监督片段 | `multiscale_tcn` Grooming 误报帧率 | `tcn` Grooming 误报帧率 | `multiscale_tcn` Rear 误报帧率 | `tcn` Rear 误报帧率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Static` | 85 | **18.8%** (1,330 / 7,057) | 10.1% (712 / 7,057) | **20.9%** (1,475 / 7,057) | 13.8% (974 / 7,057) |
| `Snout-head_contact` | 33 | **15.7%** (390 / 2,492) | 6.1% (152 / 2,492) | 17.2% (428 / 2,492) | 5.5% (136 / 2,492) |
| `Snout-rear_contact` | 28 | 2.6% (34 / 1,306) | 0.0% (0 / 1,306) | **41.3%** (539 / 1,306) | 19.8% (258 / 1,306) |
| `Attack` | 8 | 17.2% (50 / 291) | 12.7% (37 / 291) | 29.9% (87 / 291) | 18.9% (55 / 291) |
| `Group locomotion` | 6 | 0.0% (0 / 771) | 0.0% (0 / 771) | 35.3% (272 / 771) | 15.2% (117 / 771) |
| `Rearing`（对 Grooming 负） | 187 | 7.7% (819 / 10,695) | 5.1% (544 / 10,695) | — | — |
| `Grooming`（对 Rear 负） | 33 | — | — | 2.5% (179 / 7,261) | 2.2% (160 / 7,261) |
| `Moving` | 159 | 0.0% (2 / 9,998) | 0.0% (0 / 9,998) | 4.8% (477 / 9,998) | 1.2% (115 / 9,998) |
| `Approach` / `Chasing` | 84 / 4 | 0.0% / 0.0% | 0.0% / 0.0% | 0.3% / 0.0% | 0.0% / 0.0% |

### 5.3 Top 错误样本提示

- **高置信冲突错例（建议优先复核标注）**：
  - `C__Rearing__Rearing_WIN_20260920_10_31_19_Pro_part004_002483-002783`（298 帧）：`multiscale_tcn` 与 `tcn` 均以近乎全帧高置信度预测为 `grooming`（均值 `0.918 / 0.878`）而几乎不预测 `rear_climb`（均值 `0.032 / 0.010`），造成 Grooming FP=298/286 与 Rearing FN=298，极可能是原始标签或过渡段与理毛混淆。
- **典型静态／接触误报**：
  - `C__Static__Static_WIN_20260920_10_31_19_Pro_part004_001808-002290`（`multiscale_tcn` Grooming FP=313/477）；`B__Static__f6a24c6aca876e8be173de91`（`large_arena_2`，两模型均高频误报 `rear_climb`，均值 `0.874 / 0.815`）；`D__Snout-rear_contact__Snout-rear_contact_clip-530_000000-000066`（嗅探抬身与站立姿态近似）。
- **典型长理毛漏检**：
  - `B__Grooming__3174b7c13b51e3933c456385`（`WIN_20260822_18_53_17_Pro`, 666 帧）：`multiscale_tcn` 仅部分检出（mean `0.230`, max `0.711`, FN `606`），`tcn` 漏检更重（mean `0.098`, FN `658`）。

---

## 六、本地 CLI 端到端 `predict` 实测验证

使用本地 NVIDIA CUDA 与 `runs/individual_total_2745/multiscale_tcn/best.pt` 对 4 条未修改原始片段运行 `mouse_behavior predict`，结果保存于 `runs/individual_total_2745/sample_predictions/`：

1. `val_grooming_1920x1080.json`（`F:\总数据集\Grooming\3174b7c13b51e3933c456385`, `1920×1080`, `mouse_id=1456`）：666 观测帧，输出 `grooming` mean=`0.2295` / max=`0.7114`（触发 35 个短事件，符合难例局部召回表现），`rear_climb` mean=`0.1238` / max=`0.3015`。
2. `val_rearing_1280x1024.json`（`F:\总数据集\Rearing\Rearing_clip-1307_000000-000058`, `1280×1024`, `mouse_id=3`）：59 观测帧，准确识别 `rear_climb` mean=`0.7788` / max=`0.9384`（2 个事件），`grooming` mean=`0.0004` / max=`0.0020`。
3. `val_static_1280x1024.json`（`F:\总数据集\Static\Static_clip-1304_000003-000036`, `1280×1024`, `mouse_id=2`）：34 观测帧，正确未触发任何误报事件（`events=[]`，`grooming` max=`0.1059`，`rear_climb` max=`0.4332`）。
4. `input_sample.json`（`examples/input_sample`, `1920×1080`）：track `1535` 缺失 10 帧、track `1624` 缺失 9 帧，对应 `observed=false` 帧的概率全部严格输出 `null`（`all_null=True`），未对缺失遮挡帧做虚假插值预测。

本地一键推理命令示例：

```powershell
$env:PYTHONUTF8='1'
D:\Anaconda3\envs\pytorch\python.exe -m mouse_behavior predict `
  --checkpoint "f:\deeplearn mouse\runs\individual_total_2745\multiscale_tcn\best.pt" `
  --sample "F:\总数据集\Rearing\Rearing_clip-1307_000000-000058" `
  --output "f:\deeplearn mouse\runs\individual_total_2745\sample_predictions\demo.json" `
  --device cuda
```

---

## 七、后续迭代建议

1. **按业务偏好选权重与设阈值**：若需要平衡召回与 F1，优先使用 `multiscale_tcn`；若希望压低 `Static` 与社交接触误报，优先使用 `tcn`（或在独立测试集上联合校准 `tcn` / `multiscale_tcn` 阈值）。
2. **数据与标注重点补强**：
   - 复核 `C__Rearing__Rearing_WIN_20260920_10_31_19_Pro_part004_002483-002783` 等 Top 冲突样本与 `Static` 静止弯曲姿态样本；
   - 补充 `1280×1024` 场景的 `Grooming` 样本（当前 Val 仅 5 条）及 `large_arena` 场景的 `Rearing` 样本（当前 Val 仅 1 条）。
3. **群体行为模型下一步**：当前 335 条 `audit_only` 片段中包含 289 条明确群体空间行为（`Together`, `Huddling`, `Social clustering`, `Dispersal`, `Isolation`），可在确认整笼完整群组标注后用于后续群体模型（`group` / `group_rel_geom`）训练。
