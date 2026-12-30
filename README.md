# 多鼠二维关键点行为训练项目

这是一个可以在本地运行的 PyTorch 项目：读取现有四文件样本，检查数据，训练个体或群体行为模型，评估并导出预测 JSON。当前训练输入为二维七关键点、置信度、缺失标记及几何时序特征；视频用于人工核验和数据检查。

**项目没有附带已经学会理毛、站立或群体行为的权重。**随包真实样本可用于数据检查和计算验证；训练需要另外准备对应行为的人工标注。首次使用先完成下面的安装、`inspect` 和 `smoke`，再准备训练清单。

## 1. 当前样本能做什么

真实输入位于 [examples/input_sample](examples/input_sample)，包括 `clip.mp4`、`tracks.json`、`metadata.json`、`annotation.json`。

| 检查项 | 当前情况 | 使用含义 |
| --- | --- | --- |
| 帧数 | 38 帧 | 可验证短窗口与缺失处理 |
| 局部轨迹 | 3 个 track ID | 不等于已经确认有 3 只身份稳定的小鼠；仍需人工核对 ID |
| 现有行为标注 | Attack | 不属于本项目当前的六个训练目标 |
| 耳关键点顺序 | 文件顺序与模型顺序不同 | 读取器按 metadata 中的名称重排，避免直接按列号解释左右耳 |
| 可监督目标 | 未提供理毛、站立/攀爬及四类群体行为的有效标签 | 这些目标保持未知，不能自动生成正例或负例 |

[examples/sample_manifest.json](examples/sample_manifest.json) 把该样本标为 `audit_only`。不要为了通过训练检查，把 Attack 改名为理毛，或把它自动当成其他行为的负例。

`smoke` 检查的是前向计算、梯度和权重保存/载入一致性。它不计算行为准确率，也不会生成供实际预测使用的训练权重。

## 2. 建议先用哪个模型

**个体行为先训练普通 TCN，再用完全相同的数据和设置训练多尺度 TCN。**BiLSTM 和 Transformer 留作同条件对照。群体行为需要明确的成员集合与事件区间，标注准备好后再开始。

| 任务 | 配置文件 | 结构 | 默认参数量 |
| --- | --- | --- | ---: |
| 理毛、站立/攀爬 | `configs/tcn.json` | 普通 TCN | 100,290 |
| 理毛、站立/攀爬 | `configs/multiscale_tcn.json` | 连接中间层输出的多尺度 TCN | 100,674 |
| 个体对照 | `configs/bilstm.json` | 两层 BiLSTM，每方向 48 单元 | 95,810 |
| 个体对照 | `configs/transformer.json` | 64 维、4 头、2 层时间 Transformer | 70,658 |
| 群体对照 | `configs/skeletr_mouse_base.json` | SkeleTR 思路的小鼠适配实现 | 128,453 |
| 群体候选改进 | `configs/skeletr_mouse_relative.json` | 在相同结构中增加相对几何注意力偏置 | 128,809 |

参数量对应当前默认配置：个体输入 53 维、输出 2 类；群体输出 4 类、6 个候选群体槽位。修改宽度、层数或槽位数后，参数量也会变化。

个体输出类别固定为 `grooming` 和 `rear_climb`，后者包含站立与攀爬。群体输出固定为 `aggregation`、`huddle`、`dispersion`、`synchrony`，分别对应社会聚集、扎堆、散开、社会同步。当前没有攻击、接近或追逐的分类头。

### 模型比较的边界

普通和多尺度 TCN 使用同一份 53 维输入。默认都是四个双卷积残差块，卷积核 3，膨胀率 1、2、4、8，通道 64，dropout 0.1；区别是分类头只用末层，还是连接各层输出。

个体模型通过统一的 61 点中心窗口预测每一帧。TCN 用等价的卷积快速路径，BiLSTM 和 Transformer 逐批计算中心窗口。若真实采样率为 30 Hz，61 点首尾跨度为 2 秒；这不是把每两秒压成一个标签。模型使用未来上下文，适合离线分析。

群体基础版已经使用场景坐标、空间范围、时间和运动信息。相对版增加关系建模方式；不能将比较解释为“只有相对版才获得位置数据”。两者均为本项目独立实现的 **SkeleTR-inspired** 模型，不是官方 SkeleTR 复现，不载入人体动作权重，也不沿用原论文的准确率。模型改动是否有效，要由独立测试数据决定。

## 3. 安装

在解压后的项目根目录打开终端。建议新建独立 Python 环境，避免修改已有 YOLO 环境。项目要求 Python 3.10 及以上；本次 CPU 检查使用 Python 3.12、PyTorch 2.15.0+cpu。

```bash
python -m venv .venv
```

按系统激活环境：

| 系统 | 激活命令 |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Linux / macOS | `source .venv/bin/activate` |

若 PowerShell 不允许执行激活脚本，可把后文的 `python` 换成 `.\.venv\Scripts\python.exe`，直接使用该环境，无需修改系统执行策略。

先到 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 选择自己的系统与计算平台，并在当前环境执行它给出的安装命令。使用 NVIDIA GPU 时，应选择支持自己显卡及驱动的 CUDA 构建；CPU 检查则选择 CPU 构建。随后安装本项目：

```bash
python -m pip install -e ".[test]"
```

确认环境：

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
python -m mouse_behavior --help
```

训练命令中的 `--device cuda` 需要上面的 CUDA 检查为 `True`。也可以使用 `--device cpu` 完成运行验证或较小任务。本次交付在 CPU 上验证了模型和关键流程，尚未在你的 GPU 上实测速度、显存与训练表现。

## 4. 先运行检查与计算验证

```bash
python -m mouse_behavior inspect --sample examples/input_sample --output reports/inspect.json
python -m mouse_behavior smoke --sample examples/input_sample --output reports/smoke.json
```

`inspect.json` 包含关键点重排、各 ID 的观察/缺失帧、特征形状、现有标签、未知目标及原始文件校验值。如果系统已安装 `ffprobe`，还会附带视频容器检查结果。

`smoke.json` 会逐个检查六个模型，并明确记录 `behavior_accuracy_evaluated=false` 与 `trained_weights_created=false`。看到这些字段是正常结果：当前 Attack 样本没有被伪造成理毛或群体训练数据。

运行自动测试：

```bash
python -m pytest -q
```

测试覆盖缺失帧、padding、可变鼠数、模型梯度、标签掩码及相关数据约束。最终测试数量与完整审查结果以随包检查报告为准。

## 5. 准备自己的数据与训练清单

每个样本目录包含同名的四个文件。将已有样本放入例如 `D:/mouse_data`，再生成清单：

```bash
python -m mouse_behavior make-manifest --data-root D:/mouse_data --output my_manifest.json
```

生成器只收集目录，不会自动决定训练标签。所有条目的 `split` 初始为 `unassigned`。打开清单，人工核对以下内容：

1. `session_id`：同一次原始连续录制切出的片段，必须属于同一录制会话。
2. `arena_id`：确认笼号。多笼视频还要填写相应的 `arena_box`。
3. `split`：按完整录制会话分成 `train`、`val`、`test`，不能随机分相邻帧或同一事件的重叠片段。
4. `label_granularity`：只有片段中出现过某行为的信息时，用 `clip_presence`；起止帧确实表示事件边界时，才用 `event_span`。
5. 人工复核状态、正事件和负例覆盖：依据真实标注填写，具体见 [数据与标注约定](docs/DATA_CONTRACT.md)。

生成器可能先用源视频文件名填写 `session_id`。这仍需核验：同一录制被另存为不同文件时，应保持同一个真实 session；不能通过改名把同次实验拆进不同 split。当前只有一次原始录制时，多切一些片段也不能产生独立验证集。

### 个体标签的最低要求

当前个体训练同时学习理毛和站立/攀爬。两个类别各自都需要明确正例与经过人工核查的负例。`individual_coverage` 表示“这一时段对这些鼠、这些行为已经完整检查过”，其中正事件仍由 `annotation.json` 提供；它不是自动生成负样本的开关。

未被检查的帧保持未知。仅有 Attack 标注不能证明理毛或站立不存在。待复核事件与完整覆盖声明冲突时，程序会拒绝该样本，要求先处理标注冲突。

默认 `clip_presence` 使用时间最大值池化做多实例学习：只要求某个已观察时刻能支持该片段的行为存在。它没有提供真实开始/结束位置，因此使用这类标签训练后，逐帧结果及事件边界还需要事件区间标注验证。

### 群体标签的最低要求

群体训练必须使用 `event_span`，并给出事件的实际参与 ID，每个群体至少 3 个成员。画面里出现 3 个 ID，本身不是群体行为标签。标注应覆盖窗口中心所发生的群体；38 帧窗口的默认中心为第 18 帧，帧号从 0 开始。

一个窗口可以同时有多个群体，也允许成员集合重叠。默认有 6 个群体预测槽位、最多 20 个局部鼠槽位；这分别是候选群体数和鼠数的限制。

只有完整检查了中心时刻当前四类群体行为及其所有群体，才将 `complete_group_annotation` 设为 `true`。否则保持 `false`，未标出的群体和未确认类别仍未知。群体训练需要正群体，也需要一部分经过完整复核的窗口，以学习不存在群体的情况。当前配置同时训练四类群体行为，因此每一类都需要明确正例与负例；仅准备一类标签还不能通过这套四类配置的训练预检。

## 6. 从普通 TCN 开始训练

补齐清单与标签，并准备不同录制会话的训练、验证数据后执行：

```bash
python -m mouse_behavior train --config configs/tcn.json --manifest my_manifest.json --output runs/tcn --device cuda
```

每次试验使用新的输出目录。训练会保存配置、数据预检、训练历史及按验证损失选择的 `best.pt`。缺少目标标签、缺少明确负例、时间网格不符合配置或数据划分发生泄漏时，入口会明确报错。

然后只更换模型配置和输出目录，比较多尺度 TCN：

```bash
python -m mouse_behavior train --config configs/multiscale_tcn.json --manifest my_manifest.json --output runs/multiscale_tcn --device cuda
```

BiLSTM 和 Transformer 对照使用相同的命令形式，分别将配置换为 `configs/bilstm.json`、`configs/transformer.json`，并使用独立输出目录。保持清单、采样率、输入特征、中心窗口及阈值选择方法一致。

群体标注准备好后，可以运行：

```bash
python -m mouse_behavior train --config configs/skeletr_mouse_base.json --manifest my_manifest.json --output runs/group_base --device cuda
python -m mouse_behavior train --config configs/skeletr_mouse_relative.json --manifest my_manifest.json --output runs/group_relative --device cuda
```

## 7. 评估与导出预测

在独立测试集评估已训练模型：

```bash
python -m mouse_behavior evaluate --checkpoint runs/tcn/best.pt --manifest my_manifest.json --split test --output reports/tcn_test.json --device cuda
```

个体结果分别报告事件区间标注对应的帧级指标，以及弱标签对应的片段级指标。群体结果在完整复核窗口上统计包含成员匹配的指标；成员集合采用 Jaccard 匹配，不能只凭类别相同算正确。不要用测试集调阈值或选择模型。

预测一个符合四文件约定的新样本：

```bash
python -m mouse_behavior predict --checkpoint runs/tcn/best.pt --sample D:/mouse_data/clip_001 --output predictions.json --device cuda
```

对未裁剪的多笼视频，预测时另加 `--arena-box`，后接所选笼在当前 clip 坐标系中的 x、y、width、height 四个数。它不会自动读取某个 manifest 条目的笼区域，需与训练时的区域和尺度约定一致。

个体预测包含逐帧概率与连续超过阈值的候选事件。缺失帧的概率为 `null`，缺失会切断事件；当前没有额外的时长先验或短间隙合并。输出事件使用 `end_frame_exclusive`，不能直接覆盖原始 `annotation.json`。

群体预测描述输入窗口中心，给出群体是否存在、成员及行为概率。`query_index` 只表示当前窗口的预测槽位，不是长期群体 ID。长视频的逐窗关联和长期群体身份跟踪需要后续模块。

预测命令需要本项目训练产生的 checkpoint。检查或 smoke 阶段的随机初始化结果不能用于行为统计。

## 8. 常见问题

| 提示或现象 | 应如何处理 |
| --- | --- |
| `No known labels` | 补充当前目标的真实人工标注；Attack 仍保持其原始含义 |
| 要求正例和负例 | 核验两个个体类别的正事件，并填写真实完成的标注覆盖 |
| 采样率与配置不符 | 核对采集时间、tracks 时间和视频时间；先建立经过验证的统一时间网格 |
| 相同 source/session 出现在不同 split | 将同次录制的片段放回同一 split，使用独立录制作验证/测试 |
| 被标注成员不在所选笼或轨迹中 | 核对 `mouse_ids`、笼区域与片段内 ID 连续性 |
| CUDA 不可用 | 检查是否为对应硬件的 GPU 版 PyTorch，或先用 `--device cpu` |
| 输出概率不准 | 先检查标签、身份、缺失和独立验证表现；运行成功不代表完成训练验证 |

默认训练预检面向约 30 Hz 的可靠时间网格，评估和预测也会检查时间网格。明显不同或不规则的采样会被拒绝；程序不会自动把错误的墙上时间、丢帧或 nominal FPS 修复成真实采集时间。更改 `expected_fps` 前，应先确认真实时间依据，并重新考虑中心窗口覆盖的秒数。

## 9. 项目导航与方法来源

| 文件或目录 | 用途 |
| --- | --- |
| [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) | 字段、坐标、53 维特征、标签覆盖、缺失和时间规则 |
| [mouse_behavior/data.py](mouse_behavior/data.py) | 数据读取、监督构建、batch 组装 |
| [mouse_behavior/models/individual.py](mouse_behavior/models/individual.py) | 四个个体模型 |
| [mouse_behavior/models/group.py](mouse_behavior/models/group.py) | 两个群体模型变体 |
| [mouse_behavior/losses.py](mouse_behavior/losses.py) | 掩码损失、时间池化与群体集合匹配 |
| [mouse_behavior/engine.py](mouse_behavior/engine.py) | 训练、验证、测试与 checkpoint |
| [configs](configs) | 可直接传给训练命令的 JSON 配置 |
| [tests](tests) | 可重复运行的自动测试 |

方法参考：

- **TCN**：Bai、Kolter、Koltun，2018，[原论文](https://arxiv.org/abs/1803.01271)、[作者代码](https://github.com/locuslab/TCN)。本项目采用适合离线中心窗口的对称卷积版本。
- **SkeleTR**：Duan 等，ICCV 2023，[原论文](https://openaccess.thecvf.com/content/ICCV2023/html/Duan_SkeleTR_Towards_Skeleton-based_Action_Recognition_in_the_Wild_ICCV_2023_paper.html)、[作者仓库分支](https://github.com/kennymckormick/pyskl/tree/skeletr)。本项目借鉴个体骨架动态与个体间交互分开建模的思路，另外实现小鼠七点输入、掩码和群体集合输出，不是官方实验复现。
- **DETR**：Carion 等，ECCV 2020，[原论文](https://arxiv.org/abs/2005.12872)、[官方代码](https://github.com/facebookresearch/detr)。本项目参考查询槽位与集合匹配思路，不使用 DETR 检测器或其预训练权重。

这些来源解释结构思路，不构成本项目已经取得相同识别效果的证据。
