# 当前交付说明：SST-2 单层 LSTM

本次交付以用户确认的 **1 层 LSTM + 1 层 FC、hidden size 128** 为正式模型，采用可微调的 GloVe 6B 300d 词向量、较小的 embedding 学习率，以及 warmup/cosine 调度。正式结果统一取完整训练 **15 epochs 后的 checkpoint**。seeds 42/43/44 的验证准确率为 **81.57% ± 0.29%**，测试准确率为 **83.05% ± 0.75%**。

这是当前确认采用的配置和交付端点。历史实验中的验证集决策、早停补充和失败路线保留原记录，不能替换为“warmup/cosine 在所有选型口径下都胜出”。

## 给 C 的阅读顺序与文件索引

| 用途 | 最新文件 |
| --- | --- |
| 正式配置 | [final_config.json](../results/current_delivery/final_config.json) |
| 主结果与逐种子结果 | [summary.csv](../results/current_delivery/summary.csv)、[runs.csv](../results/current_delivery/runs.csv) |
| 从 TF-IDF 到当前模型的 10 行总表 | [交付副本](../results/current_delivery/experiment_progression.csv)、[源总表](../results/experiment_progression.csv) |
| 正式 LSTM 逐句预测 | [preds_lstm.csv](../results/current_delivery/canonical_preds/preds_lstm.csv) |
| LSTM 逐句概率 | [lstm_probabilities.csv](../results/current_delivery/canonical_preds/lstm_probabilities.csv) |
| 两个 TF-IDF baseline 预测 | [preds_nb.csv](../results/current_delivery/canonical_preds/preds_nb.csv)、[preds_lr.csv](../results/current_delivery/canonical_preds/preds_lr.csv) |
| 历史 RNN 对照预测 | [preds_rnn.csv](../results/current_delivery/canonical_preds/preds_rnn.csv)，RNN h128、seed42、第 15 轮 |
| 实际学习率曲线 | [PNG](../results/current_delivery/figures/lr_schedule.png)、[PDF](../results/current_delivery/figures/lr_schedule.pdf) |
| 每轮 train/validation/test 曲线 | [PNG](../results/current_delivery/figures/epoch_curves.png)、[PDF](../results/current_delivery/figures/epoch_curves.pdf) |
| 独立复现一致性证据 | [reproduction_verification.json](../results/current_delivery/reproduction_verification.json)，seed42 的权重、训练轨迹和预测与原实验完全一致 |
| 当前预测错误分析 | [negation_summary.csv](../results/current_delivery/error_analysis/negation_summary.csv)、[negation_accuracy.png](../results/current_delivery/error_analysis/negation_accuracy.png) |
| 来源、环境、文件哈希 | [provenance.json](../results/current_delivery/provenance.json)、[inventory.json](../results/current_delivery/inventory.json) |
| 独立复现入口 | [src/run_final.py](../src/run_final.py)、[固定版本依赖](../requirements-experiments.txt) |
| 数据统计与图 | [analysis.json](../results/data_analysis/analysis.json)、[dataset_overview.png](../results/data_analysis/dataset_overview.png) |

`results/current_delivery/` 是本次交付的统一入口。`summary.csv` 分别标记 `epoch15_primary` 和 `bce_early_stop_supplement`；`runs.csv` 的 6 行是 3 个种子 × 2 个端点，不是 6 次独立训练。`final_config.json` 使用可交给训练器的 `{final_lstm: 配置}` 结构，向量路径为可迁移的仓库相对路径。其他实验目录用于追溯，不应从旧目录取同名预测文件代替当前正式预测。正式 LSTM 预测固定使用 **seed 42、第 15 轮**，并未按测试分数挑选种子；其测试准确率为 **83.91%**，不能当作三种子均值。

## 数据和预训练词向量来源

数据由 [src/data.py](../src/data.py) 下载自 Hugging Face 的 [SetFit/sst2](https://huggingface.co/datasets/SetFit/sst2)，保留其现有 train/validation/test 划分，分别为 **6,920 / 872 / 1,821** 条句子。标签 `0` 表示负面、`1` 表示正面。没有重新划分，也没有使用更大的、包含短语级训练样本的另一种 SST-2 训练集。

预处理为 lowercase 后按空白分词。词表只从训练文本构建，`min_freq=2`、上限 20,000，实际得到 **7,142** 项，包含 PAD 和 UNK。最大长度为 128；本数据的句子长度均未达到该限制。packed sequences 排除 padding 对循环计算的影响。详细长度、类别分布和重复样本统计见 [数据分析目录](../results/data_analysis/)。

词向量来自 [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) 官方的 `glove.6B.zip` 中 `glove.6B.300d.txt`：以约 6B tokens 训练、原始词表 400,000 项、每词 300 维。它是已有的通用预训练结果，本项目没有另外设计或训练语言预训练任务。

为加快读取，本地实验使用训练词表匹配子集 `data/pretrained/glove.6B.300d.task-vocab.txt`，其中 **7,063** 行向量从官方文件按原字节复制；子集不重新训练或改写数值，也不使用验证/测试文本筛词。完整来源与子集是两个不同文件，各自有 SHA256；不要把子集行数当成 GloVe 的原始词表大小。模型仍使用训练数据定义的 7,142 项词表，预训练向量不会自动扩充它。未覆盖项保留相同种子下的随机初始化，PAD 保持为零；embedding 随正式任务一起微调。

## 正式模型与训练设置

| 项目 | 当前配置 |
| --- | --- |
| 模型 | 单向 LSTM，`num_layers=1`、`hidden_size=128` |
| 分类层 | `fc_layers=1`，`Linear(128, 1)` 输出 logit |
| 词向量 | GloVe 6B 300d，`trainable_embeddings=true` |
| 句子表示 | `pooling=last`，取最后一个有效 token 的隐藏状态 |
| Dropout | 输出状态进入分类器前 `p=0.5`；循环层内部 dropout 为 0 |
| 损失与优化器 | 平均二元交叉熵 BCE；Adam；无 L1/L2、无 weight decay |
| 峰值学习率 | LSTM/FC `1e-3`；embedding `3e-4` |
| 调度 | `warmup_cosine`，`warmup_ratio=0.03`，`min_lr_ratio=0.01` |
| 学习率下限 | LSTM/FC `1e-5`；embedding `3e-6` |
| 训练预算 | 15 epochs，batch size 64，每轮 109 次更新，共 **1,635** 次 |
| Warmup | 前 **50** 次更新；第 50 次达到峰值 |
| 梯度裁剪 | 全局梯度范数 1 |
| 报告种子 | 42、43、44；全部报告，不挑选测试最好的种子 |
| 参数量 | embedding **2,142,600**；LSTM **220,160**；FC **129**；总计 **2,362,889**，均可训练 |

学习率在每次 `optimizer.step` 前设置。令更新编号为 `t=1,...,1635`，两组学习率共享倍率：前 50 次为 `t/50`；之后为 `0.01 + 0.99 × (1 + cos(π × (t−50)/1585))/2`。第 1 次倍率为 0.02，第 50 次为 1，第 1,635 次恰为 0.01。实际记录和曲线可由 `lr_history.csv` 与交付图核对。

## 主线总表

以下神经模型都采用 **seeds 42/43/44、第 15 轮端点、均值 ± 样本标准差**，单位为百分比。TF-IDF 两项是各自一次训练后的结果，不含“三种子标准差”，也没有神经网络的 epoch 口径。TF-IDF 使用 unigram + bigram，并在验证集选择超参数。

| 阶段 | 模型或累计改进 | 测试准确率 % |
| --- | --- | ---: |
| TF-IDF baseline | Naive Bayes | 81.88 |
| TF-IDF baseline | Logistic Regression | 79.68 |
| 最初尝试 | RNN h128，随机 128d，dropout 0 | 73.48 ± 1.41 |
| 最初尝试 | RNN h304，随机 128d，参数量匹配对照 | 71.96 ± 1.95 |
| 最初尝试 | LSTM h128，随机 128d，dropout 0 | 77.36 ± 1.10 |
| 最初尝试 | LSTM h128，随机 128d，dropout 0.2 | 76.51 ± 1.92 |
| 改进起点 | LSTM h128，随机 128d，dropout 0.5 | 77.85 ± 1.08 |
| 采纳改进 1 | 换成可微调 GloVe 6B 300d | 80.63 ± 0.62 |
| 采纳改进 2 | embedding 学习率从 `1e-3` 降至 `3e-4` | 82.32 ± 0.22 |
| 采纳改进 3 | 加 50-step warmup + cosine 到指定下限 | **83.05 ± 0.75** |

总表 [experiment_progression.csv](../results/experiment_progression.csv) 为每行提供源文件、配置 ID、种子、端点及主线增量。三个采纳步骤的测试均值增量约为 **+2.78、+1.68、+0.73 个百分点**。第一步同时把 embedding 维度从 128 改为 300，因此不能把其全部收益因果归结为“有无预训练”。相同 100d 下的预训练/随机对照另见单种子 pilot。

## 结果口径：固定 15 轮与早停补充

| 当前 1 LSTM / 1 FC + 调度 | 验证准确率 % | 测试准确率 % |
| --- | ---: | ---: |
| **正式：第 15 轮** | **81.57 ± 0.29** | **83.05 ± 0.75** |
| 补充：validation-BCE 早停回放 | 81.00 ± 1.53 | 81.71 ± 0.98 |

早停规则预先固定为：验证 BCE 严格下降才算改进，`min_delta=0`、`patience=3`，恢复到此前最低验证 BCE 的 epoch；相同 BCE 保留较早的 epoch。三种子的恢复轮次为 **3 / 4 / 2**，回放停止轮次为 **6 / 7 / 5**。为了绘制完整轨迹，实际仍训练和评估了全部 15 轮；回放结果不代表节省了实际训练计算。

原调度实验的跨配置选型规则，是比较各运行在 BCE 规则选定 checkpoint 上的平均验证准确率，再以更低验证 BCE 打破平局。该冻结决策选择了 **`fixed_lr`**，没有选择 `warmup_cosine`。当前采用调度和第 15 轮，是后续用户确认的交付配置；不得把它写成该早停验证协议的胜者。原始 [selection.json](../results/warmup_cosine/selection.json) 和 [report.json](../results/warmup_cosine/report.json) 保持不变。

样本标准差反映这三个训练种子的波动，不是置信区间。后续实验反复查看同一测试集，因而这些改进是探索性结果；新增训练种子不能替代全新测试数据。第 15 轮测试 BCE 约为 0.825，仍高于早停补充的约 0.417；更高分类准确率并不同时保证更低 BCE。

## 独立复现

从仓库根目录执行。当前入口只依赖代码、三个数据 CSV 和官方 GloVe 文件，**不依赖任何历史实验的 control run 或 checkpoint**。

```bash
pip install -r requirements-experiments.txt
python -m unittest discover -s tests -v
```

[requirements-experiments.txt](../requirements-experiments.txt) 固定本轮实验的 Python 包版本；原 [requirements.txt](../requirements.txt) 保留基础依赖入口。原实验使用一张 NVIDIA RTX PRO 6000 Blackwell GPU、4 个 CPU 线程和 PyTorch 2.7.1+cu128。完整环境与来源哈希见 [交付 provenance](../results/current_delivery/provenance.json)。历史报告中的集群绝对路径仅用于追溯；全新 clone 应使用这里的新入口及本地向量路径，不依赖那些路径。独立运行新入口的 seed42 后，全部模型权重、15 轮非计时训练轨迹、GPU 测试指标和预测文件均与原实验精确一致，见 [复现证据](../results/current_delivery/reproduction_verification.json)。不同软硬件可能产生数值差异。

若数据缺失，运行 `python src/data.py`。若官方 GloVe 300d 文件缺失，运行：

```bash
python src/download_glove.py \
  --archive-url https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip \
  --member glove.6B.300d.txt
```

该工具从官方 ZIP 中提取指定成员，并校验大小和 CRC32，另存来源与 SHA256。若完整文件已经存在，请跳过下载命令；下载工具会拒绝覆盖已有文件。可选地，从已校验的完整文件生成只含训练词表的加速子集：

```bash
python src/download_glove.py \
  --filter-source data/pretrained/glove.6B.300d.txt \
  --asset old300 --dimension 300
```

训练正式配置：

```bash
python src/run_final.py \
  --embedding-path data/pretrained/glove.6B.300d.txt \
  --output-dir results/final_repro \
  --device auto --num-threads 4 --seeds 42 43 44
```

若已执行上述可选过滤步骤，也可以把 `--embedding-path` 改为 `data/pretrained/glove.6B.300d.task-vocab.txt`。请使用新的输出目录；默认输出为 `results/final_repro`。入口锁定正式模型、15 轮和调度参数，只开放向量路径、设备、CPU 线程、种子和输出目录。

运行顺序为：完整训练所有种子 → 写入仅用验证信息的早停补充决策 → 评估测试集。输出包括 `configs.json`、`protocol.json`、`source_provenance.json`、`selection.json`、`summary.csv`、`runs.csv`，以及各 `runs/final_lstm_seedXX/` 中的配置、训练日志、学习率日志、15 份逐 epoch checkpoint、测试曲线和预测。`summary.csv` 中 `final_epoch` 是主结果，`validation_bce_early_stop` 是补充；旧式 best-validation-accuracy checkpoint 不能替换这两个声明的端点。复现应同时核对数据、词表、向量覆盖和训练预算。

## 预测文件与仓库范围

正式 `preds_lstm.csv`、`preds_nb.csv`、`preds_lr.csv` 都使用 `text,label,pred` 三列，保留 `data/test.csv` 的原始行序，共 1,821 行。`preds_rnn.csv` 是历史 RNN h128 的对照，不是当前模型。LSTM 概率单独保存在 `lstm_probabilities.csv`，以免被通用 `preds_*.csv` 工具误当成另一个分类器。

```bash
python src/error_analysis.py \
  --predictions-dir results/current_delivery/canonical_preds \
  --output-dir results/current_delivery/error_analysis
```

该命令已对当前四组预测实际运行；结果见 [error_analysis/](../results/current_delivery/error_analysis/)。它读取当前交付预测，输出到独立目录，避免使用根 `results/` 中保留的历史同名文件。

GitHub 交付包含代码、测试、数据分析、汇总 CSV、PNG/PDF、正式预测和来源清单。体积较大的官方词向量、训练权重和原始逐运行目录留在本地，不随 Git 上传。因此读报告无需额外下载；直接载入训练权重做推理需要本地 checkpoint，或先按上述命令重新训练。[scripts/prepare_current_delivery.py](../scripts/prepare_current_delivery.py) 可从已有本地原始运行重建交付导出，`--copy-checkpoint` 另外复制 seed42 权重；它不替代新 clone 的 `run_final.py` 训练入口。

## 历史实验与未采纳路线

| 实验 | 简要结论与证据 |
| --- | --- |
| 最初架构、dropout、L1/L2 | [原固定 15 轮报告](../results/b_fixed15/HANDOFF_TO_C_ZH.md)记录了随机 128d embedding 下的阶段搜索。其验证选择为 L1=1e-4，属于历史选型；当前模型无 L1/L2。旧五种子结果不能混入本次三种子总表。 |
| 预训练 × mean pooling | [单 seed42 pilot](../results/pretrained_pooling_seed42/report.json)：100d 下预训练有帮助，mean pooling 未改善该固定预算结果；当前保留 last。 |
| 冻结 GloVe | [冻结对照](../results/glove_freeze_seed42/report.json)：单 seed42，冻结后的第 15 轮低于可微调对照；当前继续微调。 |
| 词向量来源、维度与加宽 | [三种子 scaling](../results/dolma_scaling/report.json)：Dolma 和增大 hidden size 未改善该设置的第 15 轮结果；保留 GloVe 6B、hidden128。 |
| 更小 embedding 学习率 | [学习率与早停实验](../results/early_stop_embed_lr/report.json)：采纳 embedding LR `3e-4`；固定 15 轮与早停端点分列。 |
| hidden32 / hidden64 | [小模型实验](../results/small_hidden/report.json)：精度未优于 hidden128；embedding 参数保持不变，缩小循环层对总参数量的削减有限。 |
| 1/2 层 LSTM × 1/2 层 FC | [深度 2×2](../results/depth_h128/report.json)：未形成当前交付要采纳的改进；固定与早停端点均保留。 |
| 1 LSTM / 1 FC 加调度 | [调度实验](../results/warmup_cosine/report.json)：当前第 15 轮交付来源；早停验证选型仍为 fixed LR。 |
| 2 LSTM / 2 FC 再加同调度 | [深层调度实验](../results/warmup_cosine_lstm2_fc2/report.json)：第 15 轮测试 **82.57% ± 0.40%**，低于当前浅层的 **83.05% ± 0.75%**；未采纳。其早停结果为 81.53% ± 2.26%，也未提供稳定优势。 |

这些报告保留了各实验的真实种子数、控制因素、选型规则与检查结果。单种子 pilot 只能提供线索；不同训练设置下的更高补充 checkpoint 分数不能穿插进统一第 15 轮的主线表。
