# SST-2 Sentiment: Baselines vs. LSTM

## Start here

This repository provides a **lightweight handoff for C**: code, protocols, 16
correctness tests, results covering all 55 training runs, 11 PNG/PDF figure pairs,
diagnostic summaries, and canonical seed-42 predictions. Trained checkpoints,
raw per-run logs, pipeline logs, and local delivery ZIPs are excluded from GitHub.

- [中文快速入口与文件清单](results/b_fixed15/GITHUB_DELIVERY.md)
- [中文实验说明](results/b_fixed15/HANDOFF_TO_C_ZH.md)
- [English experimental report](results/b_fixed15/HANDOFF_TO_C.md)
- [Fixed-epoch protocol](docs/FIXED15_EXPERIMENTS.md)

## Current fixed 15 epoch study

The completed study contains 51 selection runs and 4 confirmation runs. Every run
uses exactly 15 epochs and 1,635 optimizer updates, without early stopping.
Primary results use the epoch-15 checkpoint; best-validation checkpoints are
labelled secondary results. Selection seeds 42/43/44 choose dropout, LSTM width,
and L1/L2 regularization using validation data only. Seeds 45/46 check the frozen
final configuration and its matching no-penalty control.

Validation selected LSTM hidden=128, dropout=0.5, and L1=1e-4. Its five-seed test
accuracy is **77.21% ± 0.75%**, compared with **77.86% ± 0.81%** for the matching
no-L1/L2 control: the validation gain did not translate into a test-accuracy gain.
The recorded validation selection is retained. TF-IDF NB and LR achieve 81.88%
and 79.68%, respectively. SDs describe training-seed variation, not confidence
intervals. The reused test set makes this an exploratory follow-up study.

The full candidate grid and all seeds remain visible in
[summary.csv](results/b_fixed15/summary.csv),
[runs.csv](results/b_fixed15/runs.csv),
[confirmation_runs.csv](results/b_fixed15/confirmation_runs.csv), and
[five-seed results](results/b_fixed15/robustness_5seed.csv).

## Setup and reproduction

```bash
pip install -r requirements.txt
python src/data.py          # only needed if the shared CSVs are absent
python -m unittest discover -s tests -v
python src/run_staged.py --output-dir results/b_fixed15_repro --device auto --num-threads 4 --no-publish
```

Use a fresh output directory for reproduction; `--no-publish` preserves the
published shared prediction files. The staged runner recreates the omitted raw
training artifacts before generating the reports. Summarization and gradient
diagnostics require these local training artifacts; the lightweight GitHub copy
alone does not contain model weights. No ZIP download is needed to read the
included reports, tables and figures.

On the existing cluster environment, run `bash scripts/run_fixed15.sh` within an
allocated compute step. Configure `SST2_PYTHON`, `SST2_DEVICE`, `SST2_THREADS`, and
`SST2_OUTPUT_DIR` as needed. Checkpoints remain available locally and can be
provided separately if C needs inference without retraining.

## Baselines and prediction interface

```bash
python src/baselines.py       # TF-IDF unigram+bigram NB and Logistic Regression
python src/error_analysis.py  # negation comparison over shared predictions
```

Shared predictions use `text,label,pred` in the original `data/test.csv` row order.
The [canonical predictions](results/b_fixed15/canonical_preds/) distinguish the
selected LSTM, RNN, no-penalty LSTM control, and best-checkpoint supplement. Neural
canonical files use fixed seed 42 and are distinct from multi-seed mean scores.

## Earlier experiment context

The earlier early-stopping study is preserved locally. Its full run directory and
archives are excluded from this lightweight delivery. The current repository
retains the [paired comparison](results/b_fixed15/early_stopping_vs_fixed15.csv)
and [comparison summary](results/b_fixed15/early_stopping_vs_fixed15_summary.csv)
of old early-stop best checkpoints, new epoch-15 endpoints, and new within-budget
best-validation checkpoints. These explain changes in training budget and
checkpoint policy; they do not determine the current selected configuration.
