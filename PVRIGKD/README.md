# PVRIG 抗体候选排序模型

本项目用 79 条抗体序列及其结合亲和力数据训练排序模型。模型为同一母本的候选序列打分，帮助读者查看各条候选在所属组中的相对位置。发布包提供训练数据、完整训练与推理代码、第 25 轮权重、8,000 条候选的模型分数，以及 2026 年 7 月提交的 50 条候选。

**阅读结果**　将仓库下载至本地，使用浏览器打开 [index.html](index.html)，即可离线查看训练曲线、复现记录和 50 条候选的排名。

**获取权重**　[完整项目包 PVRIG-KD79-v1.0.0.zip](https://github.com/yufengwhy/sicbc/releases/download/v1.0.0/PVRIG-KD79-v1.0.0.zip) 包含训练与推理代码、数据和第 25 轮权重。解压后进入 `PVRIG-KD79` 目录，运行 `python verify.py --with-weights` 即可核对文件。

通过 Git 克隆或下载源码 ZIP 的读者，可在项目根目录运行 `python get_weights.py --repo yufengwhy/sicbc`。脚本会下载 v1.0.0 附件，提取权重并核对 SHA-256。已有附件时可运行 `python get_weights.py --archive ../PVRIG-KD79-v1.0.0.zip`。权重清单见 [weights.json](weights.json)。

**运行复现**　使用 Python 3.12，在解压后的项目根目录执行下方命令。脚本会从外部 ESMC-600M 初始化模型，完成 25 轮训练，再使用新权重为 8,000 条候选评分。

## 1. 环境和运行

| 项目 | 实测配置 |
|---|---|
| Python | CPython 3.12.14 |
| 核心库 | PyTorch 2.13.0，esm 3.2.1.post1，safetensors 0.7.0 |
| 数值计算 | NumPy 2.3.5，pandas 3.0.1，SciPy 1.18.0 |
| 精度 | 训练 FP32，推理 BF16，推理批大小 128 |
| 依赖清单 | [requirements.txt](requirements.txt) 和 [constraints.txt](constraints.txt) 分别固定主要依赖与间接依赖，[environment.json](environment.json) 记录本次实测的 63 个软件包版本 |

基座使用 [Biohub ESMC-600M 的固定版本](https://huggingface.co/biohub/ESMC-600M/tree/a7e82012c83126b9eedb055fea9fa84b6c02f094)，对应 2026 年 7 月训练所用的文件。示例将权重保存至项目根目录的 `ESMC-600M/model.safetensors`。已有相同权重的读者可通过 `--base` 指定目录。训练与推理都会核对以下 SHA-256。

~~~text
e4232c30fd35fe2f57051ec88a703996ac94520580b4b836894207a3d45d9ff8
~~~

### 完整复现

~~~bash
python -m pip install -r requirements.txt
hf download biohub/ESMC-600M model.safetensors --revision a7e82012c83126b9eedb055fea9fa84b6c02f094 --local-dir ESMC-600M
python reproduce.py --base ./ESMC-600M
~~~

程序先核对发布包中的文件和数据，再执行训练、推理和逐项比较。结果写入 `run/reproduction/`，其中 `training/checkpoints/full_model.pt` 是新权重，`predictions.csv` 是新权重的预测结果，`reproduction.json` 是逐项复核报告。再次运行时可用 `--out run/reproduction_2` 指定新目录。

### 按需执行

| 操作 | 在项目根目录执行的命令 |
|---|---|
| 校验文件、训练数据和榜单 | `python verify.py` |
| 同时核对权重 | `python verify.py --with-weights` |
| 核对 987 个训练配对 | `python train.py --base ./ESMC-600M --audit --out run/audit` |
| 全量拟合 25 轮 | `python train.py --base ./ESMC-600M` |
| 用刚训练的模型复核 | `python reproduce.py --base ./ESMC-600M --from-training run/training --out run/check` |
| 使用发布权重推理 | `python inference.py --base ./ESMC-600M` |
| 核对推理输出 | `python verify.py --predictions run/predictions.csv` |
| 计算训练集回代的加权 Spearman | `python training_metrics.py` |

## 2. 训练数据与方法

KD 是平衡解离常数。这里保留 79 条 KD 记录，其中 59 条来自表面等离子体共振（SPR），20 条来自生物层干涉（BLI）。各条数据的来源、页码和测定方法保留在[训练表](training/kd_context_records.csv)中。

- `value_nM_best` 以 nM 表示 KD。模型使用 `pKD = 9 − log10(value_nM_best)`，数值越大代表该记录对应的亲和力越强。
- `label_source_metric` 均为 KD。`pActivity` 与 `pKD` 逐条相等。序列标注见 [cdr_masks.json](training/cdr_masks.json)。
- 训练按 `comparison_group_id` 组织 5 个比较组，组大小为 32、30、10、5、2。每组内部两两配对，共 987 对。按组内配对数量的平方根分配采样权重。
- 79 条序列参与同一次全量拟合。训练域内用同组等长序列的可变位置进行池化。候选推理沿用各母本的固定 IMGT 池化位置，见 [parents.json](data/parents.json)。

| 参数 | 取值 |
|---|---|
| 架构 | ESMC-600M，M0 排序头，隐藏层宽度 256，Dropout 0.1 |
| 训练范围 | 编码器最后两层、输出归一化层及排序头 |
| 目标 | 软标签配对排序，左侧胜率为 sigmoid((pKD 左 − pKD 右) / 0.15) |
| 优化器 | AdamW，权重衰减 0.0001 |
| 学习率 | 编码器 0.000001，排序头 0.0001 |
| 训练批次 | 每批 8 个配对，固定 25 轮，种子 7 |
| 权重选择 | 第 25 轮结束时的参数 |
| 复现设置 | PyTorch 确定性算法，固定随机种子与线程数，CUBLAS_WORKSPACE_CONFIG 取 `:4096:8` |

完整命令行参数见 [training/args.json](training/args.json)。训练入口使用全量拟合路径，模型源码与数据处理函数位于 [src/](src/)。

## 3. 训练与复现结果

![25 轮配对损失曲线](training/curve.svg)

第 1 轮配对损失为 0.466790，第 25 轮为 0.232073。[逐轮记录](training/training_history.csv)提供原始精度。

**训练集回代的加权 Spearman 为 0.990747。** 每组先对实测 pKD 和模型训练得分取平均秩，再计算秩相关系数。汇总时采用至少 3 条记录且两侧均有秩变化的组，按各组序列数加权。本次汇总覆盖 4 组、77 条序列。[分组结果](training/metrics.json)与[训练集预测](training/training_predictions.csv)可直接核对。

| 独立重训核查项 | 实测结果 |
|---|---:|
| 逐轮训练损失一致 | 25/25 |
| 参数张量逐值一致 | 27/27 |
| 权重元素总数 | 32,163,201 |
| 训练集得分最大绝对差 | 0 |
| 候选预测分数一致 | 8,000/8,000 |
| 候选名次一致 | 8,000/8,000 |
| 原提交候选名次一致 | 50/50 |

[复现报告](results/reproduction.json)记录同一模型两次独立训练的 SHA-256、参数张量、逐轮损失与预测结果校验值。[SHA256SUMS](SHA256SUMS)列出当前包中源码、文档和数据的校验值。权重的校验值见 [weights.json](weights.json)。

## 4. 候选排名

本次以 7 月提交的 50 条候选为回查对象。按母本分别重建 10 万条候选池，每条提交序列在对应组内计入一次。评分前固定各组名单。每组按原始精度分数降序排列，截取前 2,000 条，共 8,000 条。

候选分数 Δ 等于候选和对应母本的模型原始得分之差除以训练得分标准差。Δ 越高，组内排名越靠前。表中最后一列是重建池第 2,000 名的分数。

| 母本 | 提交数 | 组内名次范围 | 前 2,000 名覆盖 | 第 2,000 名 Δ |
|---|---:|---:|---:|---:|
| 20H5_LOCK12 | 14 | 351–1,802 | 14/14 | 0.456339 |
| PVRIG-A50 | 13 | 1–56 | 13/13 | 0.378608 |
| PVRIG-A104 | 12 | 1–17 | 12/12 | 0.276437 |
| A32-131 | 11 | 2–55 | 11/11 | 0.866281 |

50 条提交候选全部进入各自母本重建池的前 2,000 名，最末名次为 1,802。

发布包提供每组前 2,000 条的序列和排名。完整复现命令对这 8,000 条固定输入重新计算分数与名次。每组 10 万条重建池的哈希、入榜线和下一名分数见 [summary.json](results/summary.json)。

- [原提交 50 条 CSV](candidates/submission_50.csv) 和 [FASTA](candidates/submission_50.fasta) 保留 7 月推荐顺序和完整序列。
- [推理输入](data/top2000_inputs.csv) 仅含 `parent_id`、`sequence` 两列，各组按序列哈希排列。
- [8,000 条完整榜单](results/top2000.csv) 中，`rank` 与 `rank_last` 分别表示并列首名和末名。`position` 表示按序列哈希确定同分次序后的展示位置。
- 第 25 轮模型文件 `model/B_sigmoid_M0_seed7_KD79.pt` 保存本次微调的参数。推理脚本将其加载到指定的 ESMC-600M 基座上。
