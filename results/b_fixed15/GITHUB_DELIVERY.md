# 给 C 的 GitHub 轻量交付

直接在仓库阅读报告、表格和图即可，**无需下载 ZIP，也无需 checkpoint**。本轮共完成55次训练：51次选型运行和4次新增种子确认。下面的表保留全部配置及种子，正式选型依据验证集，测试结果不用于替换已冻结的配置。

## 先读什么

1. [中文实验说明](HANDOFF_TO_C_ZH.md)：设置、分阶段结果、结论和证据范围。
2. [英文完整报告](HANDOFF_TO_C.md)：可供报告写作参考，包含完整对照和诊断结果。
3. [主三种子结果](summary.csv)与[五种子稳健性表](robustness_5seed.csv)：制作结果表时注明种子组及第15轮端点。
4. [实验协议](../../docs/FIXED15_EXPERIMENTS.md)：模型设置、L1/L2定义、选型规则和确认种子。

## 可以写入报告的主要发现

- 同宽、无Dropout的LSTM第15轮测试准确率为77.36%±1.10%，RNN为73.48%±1.41%；参数量近似匹配的宽RNN为71.96%±1.95%。这些是选型种子42/43/44的结果。
- 验证集依次选中hidden=128、dropout=0.5、L1系数1e-4。阶段搜索对各因素的结论依赖此前的选择，不能当成所有超参数组合的联合穷举。
- 选定L1模型的五种子测试准确率为77.21%±0.75%，无L1/L2对照为77.86%±0.81%。新增确认种子的结果也未支持L1更强：其验证收益未转化为测试准确率收益。保留原定验证集选择，并列报告对照。
- TF-IDF NB和LR的测试准确率分别为81.88%和79.68%，高于上述神经模型；它们使用unigram和bigram，具有局部词序特征。
- L1/L2不改变名义参数量；近零权重不等于剪枝，本次稠密计算不能据此宣称减少FLOPs或推理加速。

所有“±”均为训练种子的样本标准差，不是置信区间。主端点统一为第15轮；验证集最佳checkpoint仅为补充。此前实验已经使用过同一测试集，因此本轮属于探索性后续实验，新增种子检验的是初始化稳定性。

## 表格与预测文件

| 内容 | 文件 | 用途 |
| --- | --- | --- |
| 全部主实验 | [runs.csv](runs.csv)、[summary.csv](summary.csv) | 51次选型运行的逐次指标与三种子均值/标准差，覆盖全部17种配置 |
| 阶段决策 | [stages.json](stages.json)、[configs.json](configs.json)、[validation_decisions.csv](validation_decisions.csv) | 完整候选集、验证集排名和冻结选择 |
| 模型规模 | [parameters.csv](parameters.csv) | 分开列出embedding、循环层、分类层、非embedding及总参数量 |
| 新种子确认 | [confirmation_runs.csv](confirmation_runs.csv)、[confirmation_summary.csv](confirmation_summary.csv)、[robustness_5seed.csv](robustness_5seed.csv) | 4次确认运行、确认2种子及合并5种子的结果；不参与选型 |
| final/best口径 | [endpoint_comparison.csv](endpoint_comparison.csv) | 第15轮主端点与15轮内验证最佳checkpoint分开比较 |
| 旧早停对照 | [逐种子表](early_stopping_vs_fixed15.csv)、[汇总表](early_stopping_vs_fixed15_summary.csv) | 说明旧best、新final、新best的训练预算及checkpoint口径差异，不参与本轮选择 |
| 正则化效果 | [regularization_weight_statistics.csv](regularization_weight_statistics.csv) | 权重范数与近零比例；不代表结构剪枝或加速 |
| 否定词与句长 | [subgroup_summary.csv](subgroup_summary.csv)、[subgroup_runs.csv](subgroup_runs.csv) | 子集准确率、样本数及训练种子波动 |
| TF-IDF与正式预测 | [baseline_comparison_seed42.csv](baseline_comparison_seed42.csv)、[canonical_preds/](canonical_preds/) | 固定seed42的逐句预测及对照，区别于多种子均值 |
| 案例 | [error_cases.csv](error_cases.csv) | 同时包含LSTM相对基线的成功与失败案例 |

`canonical_preds/preds_lstm.csv`对应验证集选定L1模型，`preds_rnn.csv`对应RNN h128，`preds_lstm_size_none.csv`对应匹配的无L1/L2 LSTM。文件均为`text,label,pred`，保持原测试行序。`preds_lstm_best_checkpoint_supplement.csv`仅用于best-checkpoint补充分析。正式神经预测固定seed42，不代表三种子或五种子均值，也不从种子中挑选最高测试分。

## 11组图分别说明什么

PNG便于GitHub预览和PPT，PDF便于缩放及排版；两种格式对应同一张图。

| 图 | PNG | PDF | 说明 |
| --- | --- | --- | --- |
| 架构比较 | [预览](figures/stage1_architecture.png) | [PDF](figures/stage1_architecture.pdf) | 同宽及近似参数匹配的RNN/LSTM准确率 |
| 架构学习曲线 | [预览](figures/stage1_architecture_learning.png) | [PDF](figures/stage1_architecture_learning.pdf) | 15轮训练/验证BCE和准确率；淡线为各种子 |
| Dropout准确率 | [预览](figures/stage1_dropout.png) | [PDF](figures/stage1_dropout.pdf) | LSTM p=0、0.2、0.5的对比 |
| Dropout学习曲线 | [预览](figures/stage1_dropout_learning.png) | [PDF](figures/stage1_dropout_learning.pdf) | 观察训练与验证轨迹、过拟合及正则化影响 |
| 训练梯度 | [预览](figures/stage1_training_gradients.png) | [PDF](figures/stage1_training_gradients.pdf) | 裁剪前全局L2及循环参数梯度RMS，用于讨论训练动态 |
| 宽度与参数量 | [预览](figures/stage2_size_vs_parameters.png) | [PDF](figures/stage2_size_vs_parameters.pdf) | hidden 32/64/128/256/512，横轴为非embedding参数量 |
| 宽度学习曲线 | [预览](figures/stage2_width_learning.png) | [PDF](figures/stage2_width_learning.pdf) | 比较各宽度15轮内的学习和泛化轨迹 |
| L1/L2系数扫描 | [预览](figures/stage3_regularization_strength.png) | [PDF](figures/stage3_regularization_strength.pdf) | 全部系数的验证/测试结果及无惩罚对照 |
| 正则化学习曲线 | [预览](figures/stage3_regularization_learning.png) | [PDF](figures/stage3_regularization_learning.pdf) | 无惩罚及分别按验证集选出的L1/L2候选；完整网格见表 |
| final与best | [预览](figures/final_vs_best_checkpoint.png) | [PDF](figures/final_vs_best_checkpoint.pdf) | 主端点与checkpoint选择补充结果，避免混用 |
| 时间步梯度 | [预览](figures/temporal_gradients.png) | [PDF](figures/temporal_gradients.pdf) | 固定长验证句子的hidden/cell梯度诊断，含距离对应样本数 |

全局梯度范数不能独自证明时间方向上的梯度消失。时间步诊断使用CPU float64检查展开等价性，LSTM hidden与cell路径分别解释；远距离样本支持减少，这些图不构成普遍因果结论。

诊断可核对[逐种子时间步汇总](diagnostics/temporal_gradient_seed_summary.csv)、[描述性汇总](diagnostics/temporal_gradient_summary.csv)、[样本](diagnostics/temporal_probe_samples.csv)及[协议](diagnostics/temporal_probe_protocol.json)。推理速度见[计时表](diagnostics/inference_benchmark.csv)和[计时协议](diagnostics/inference_benchmark_protocol.json)，仅代表所记录硬件与输入负载。

## GitHub包含与本地保留范围

仓库包含[训练与分析代码](../../src/)、[协议](../../docs/FIXED15_EXPERIMENTS.md)、[16项正确性测试](../../tests/)、上述完整结果表、11组PNG/PDF、诊断汇总/协议/样本和canonical预测。[verification.json](verification.json)保留审计结果；[experiment.json](experiment.json)和[compute.json](compute.json)记录运行环境及计算信息。

以下材料仍保留在本地，GitHub轻量版不包含：

- `runs/`原始运行目录，包括epoch/batch日志、每次运行的完整预测和全部110份final/best checkpoint。
- `pipeline.log`、旧实验`results/b/`全目录及`previous_shared_outputs/`备份。
- 本地ZIP，以及ZIP对应的`PACKAGE_CONTENTS.md`和`delivery_manifest.json`。
- `diagnostics/temporal_gradients.csv`逐时间步原始梯度表；其summary、seed_summary、protocol和samples已保留在仓库。

需要直接载入模型或进一步核查原始日志时，可以再单独提供checkpoint及所需材料。当前代码可重新生成完整训练产物；只运行summarizer或gradient probe需要先准备这些产物。

## 复现使用新目录

从项目根目录运行，避免覆盖仓库中的交付结果；`--no-publish`保留现有共享预测。

```bash
pip install -r requirements.txt
python src/data.py  # 仅在共享数据CSV缺失时需要
python -m unittest discover -s tests -v
python src/run_staged.py --output-dir results/b_fixed15_repro --device auto --num-threads 4 --no-publish
```

完整训练应在合适的计算节点执行。集群脚本及环境变量见[README](../../README.md)。
