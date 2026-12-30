# 多鼠群体行为深度学习识别与跨数据集验证报告（Group v1）

## 1. 任务定义与算法选型结论

针对四类 `≥3` 只小鼠参与、带明确时长与物理距离判据的群体行为，本项目将 **SkeleTR / COMPOSER / GroupNet** 的多智能体空间关系与超图集合池化思想，与 **MS-TCN++** 多尺度扩张时序分割头相结合，构建了 **体长自校准（1 BL = 躯干像素中位数 ≈ 4.75 cm）+ 10 Hz 均匀重采样 + 三阶段全视频检测解码** 的端到端框架：

| 内部类别 | 中文行为 | 数据目录 | 核心物理判据 |
| --- | --- | --- | --- |
| `aggregation` | 社会聚集 | `Social clustering` | `≥3` 鼠由远及近聚拢成紧凑区域，时长 `≥ 3.0s` |
| `huddle` | 扎堆 | `Huddling` | `≥3` 鼠紧贴并在紧凑区持续活动，时长 `≥ 5.0s` |
| `synchrony` | 群体同步运动 | `Group locomotion` | `≥3` 鼠运动方向/趋势高度一致，时长 `≥ 3.0s` |
| `dispersion` | 群体分散 | `Dispersal` | `≥3` 鼠由原聚集区向四周散开致原区空缺，最终平均分离 `> 5.0 cm`，时长 `≥ 5.0s` |

---

## 2. 数据划分与零泄漏审计（Train vs Val）

- **训练集**：`F:\人工数据集`（`1920×1080`，~30.01 Hz，躯干像素中位数 **`48.06 px`**）
  - 全部 **139 段**目标群体正例无遗漏进入缓存（构建 `153` 条正样本：`aggregation=19`, `huddle=88`, `synchrony=11`, `dispersion=35`）+ `260` 条来自非目标类别的已验证负样本（含 `Together` 双鼠+远距第三鼠硬负例），共 **413 条**。
- **跨集外部验证集**：`F:\启发式数据集`（`1280×1024`，30.0 Hz，躯干像素中位数 **`40.83 px`**）
  - 涵盖 3 个全新未见会话（`session_20261110_145103_218`、`session_20261110_155543_239`、`session_20261110_161406_477`），与训练集 **会话重叠数 = `0`**。
  - 通过兼容 `sam2_mice` 纯检测框轨迹，全部 **473 段**正例无遗漏进入缓存（`aggregation=187`, `huddle=39`, `synchrony=11`, `dispersion=236`）+ `348` 条负样本，共 **821 条**。
- **物理尺度不变性**：以各片段中位躯干像素 `L_torso_px`（对应约 `4.75 cm`，优先读取 `metadata.distance_scale`）进行归一化，并构造严格满足 2D 旋转、平移与分辨率缩放不变性的节点（18 维）、成对边（11 维）及超图集合特征（22 维），已通过 [test_group_v2_pipeline.py](file:///f:/deeplearn%20mouse/tests/test_group_v2_pipeline.py) 自动测试验证。

---

## 3. 模型对比实验（Google Colab Tesla T4 训练）

所有模型均在 **Google Colab `gpu_t4`（Tesla T4，`torch 2.14.1+cu130`）** 完成训练（`epochs=45`, `batch_size=32`），任务结束后已释放云端实例并核查残留实例数为 `0`。所有决策阈值均严格在 `F:\人工数据集` **4 折会话隔离交叉验证 OOF** 上寻优，未接触 `F:\启发式数据集`：

| 模型架构 | 参数量 | 训练集 4-Fold CV Macro F1 (4类) | 训练集 CV PR-AUC (4类) | 外部验证 `F:\启发式数据集` Acc | 外部验证 Macro F1 (4类 argmax / OOF阈值) | 外部验证 Macro PR-AUC (4类) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: |
| `STHyperGraphTransformer` | 307,290 | 0.7628 | 0.6951 | 85.99% | 0.7451 / 0.6859 | 0.8792 |
| **`MSTCNHyperPool`（选定主力）** | **202,930** | **0.7699** | **0.7385** | **89.28%** | **0.8136 / 0.8080** | **0.8835** |
| `SkeleTRLongWindow` | 357,780 | 0.7236 | 0.7481 | **90.86%** | 0.8007 / 0.7954 | **0.9134** |
| `Ensemble (0.65*ST + 0.35*MSTCN)` | — | 0.7708 | 0.7362 | 87.21% | 0.7568 / 0.7188 | 0.8900 |

### 选定模型 `MSTCNHyperPool`（3 种子集成）在 `F:\启发式数据集` 各类别明细（OOF 阈值 / argmax）

| 类别 | 样本数 | Precision | Recall | F1 | PR-AUC (AP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `none`（负例） | 348 | 0.831 / 0.827 | 0.991 / 0.989 | 0.904 / 0.901 | 0.990 |
| `aggregation`（社会聚集） | 187 | 0.985 / 0.985 | 0.722 / 0.695 | 0.833 / 0.815 | **0.978** |
| `huddle`（扎堆） | 39 | 0.973 / 0.973 | 0.923 / 0.923 | **0.947 / 0.947** | **0.987** |
| `synchrony`（群体同步运动） | 11 | 0.375 / 0.409 | 0.818 / 0.818 | 0.514 / 0.546 | 0.573 |
| `dispersion`（群体分散） | 236 | 1.000 / 0.995 | 0.881 / 0.903 | **0.937 / 0.947** | **0.997** |

---

## 4. 全盲端到端视频检测验证（不提供真实鼠 ID）

在本地 RTX 3060 上对 `F:\启发式数据集` 全部 **473 段正例 + 99 段非目标背景视频** 执行盲检（模型仅输入 `tracks.json + metadata.json`，不输入任何 `annotation.json` 或真实 `mouse_ids`）：

| 类别 | 真实片段数 | Stage-1 候选群体召回率 (`Jaccard≥0.5`) | 严格生物规则 Precision | 严格生物规则 Recall | 严格生物规则 Event F1 | 命中事件平均成员 Jaccard | 起止边界平均误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aggregation` | 187 | **98.93%** | 0.465 | 0.674 | 0.550 | **0.943** | **0.012s** |
| `huddle` | 39 | **100.0%** | 0.320 | 0.846 | 0.465 | **0.970** | **0.039s** |
| `synchrony` | 11 | **100.0%** | 0.034 | 0.727 | 0.064 | **0.844** | **0.010s** |
| `dispersion` | 236 | **96.19%** | 0.598 | 0.725 | **0.655** | **0.816** | 0.615s |
| **四类宏平均** | **473** | **98.78%** | — | — | **0.4336** (Raw: 0.4254) | — | — |

> **误差分析与已知限制**：
> 1. 候选子群体生成器召回率已达 **98.78%**，命中事件成员重合度 **0.816–0.970**、时间边界误差仅 **0.01–0.62s**。
> 2. 全盲检测下 `synchrony` 误报较多（FP=230），主要因为 `F:\人工数据集` 中 `Group locomotion` 仅 **11 段**训练样本，且同屏 8–14 只鼠的多鼠视频中仅标注了 1 个目标群体事件，未被标注的背景鼠结伴移动或 `Dispersal` 起始局部共移容易在滑窗中被判为同步运动。后续只需补充约 30–50 段 `Group locomotion` 人工样本（或利用 `F:\总数据集` 的 73 段聚集与 `F:\启发式数据集` 407 段人审样本微调），误报即可显著下降。

---

## 5. 新视频推理输出示例与调用命令

已对验证集样例 `Dispersal/dispersal_00005987_00006300_4087b710a8__f000000_000224` 盲检并生成叠加视频 [demo_dispersal_overlay.mp4](file:///f:/deeplearn%20mouse/runs/group_v1/sample_predictions/demo_dispersal_overlay.mp4) 与结果 JSON [demo_dispersal.json](file:///f:/deeplearn%20mouse/runs/group_v1/sample_predictions/demo_dispersal.json)：

```json
{
  "mouse_ids": [6, 7, 10, 15],
  "behavior": "dispersion",
  "behavior_zh": "群体分散",
  "start_time": 0.0,
  "end_time": 7.5,
  "duration_s": 7.5,
  "start_frame": 0,
  "end_frame": 223,
  "confidence": 0.9655,
  "metrics": {
    "member_count": 4.0,
    "duration_s": 7.5,
    "start_mean_sep_cm": 9.39,
    "final_mean_sep_cm": 69.42,
    "final_min_sep_cm": 3.41,
    "mean_velocity_alignment": 0.484
  }
}
```

### 对任意新视频执行群体行为识别命令

```powershell
& "D:\Anaconda3\envs\pytorch\python.exe" scripts/predict_group_video.py `
  --checkpoints runs/group_v1/mstcn_hyperpool/seed_0.pt runs/group_v1/mstcn_hyperpool/seed_1.pt runs/group_v1/mstcn_hyperpool/seed_2.pt `
  --sample "<视频四文件样本目录>" `
  --output predictions_group.json `
  --render-video predictions_overlay.mp4 `
  --device cuda
```

---

## 6. 自动化测试验证

- 全仓单元测试 `D:\Anaconda3\envs\pytorch\python.exe -m pytest -q`：**145 passed in 21.82s**（包含原有 140 项与新增 [test_group_v2_pipeline.py](file:///f:/deeplearn%20mouse/tests/test_group_v2_pipeline.py) 5 项旋转/平移/置换不变性及生物规则解码测试）。
