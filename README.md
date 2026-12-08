# SST-2 Sentiment: TF-IDF, RNN and LSTM
**IDS 703 Final Project** · Yiming Qin, Qianchun Zhang, Xuechun Zhao

The current delivery is a **single-layer LSTM with one linear classifier**, hidden
size 128, fine-tuned GloVe 6B 300d embeddings, and a warmup/cosine learning-rate
schedule. The user-confirmed reporting endpoint is **epoch 15**. Across seeds
42/43/44, validation accuracy is **81.57% ± 0.29%** and test accuracy is
**83.05% ± 0.75%** (mean ± sample SD).

- [Current delivery guide: configuration, results, file index and reproduction](docs/CURRENT_DELIVERY.md)
- [Current delivery files](results/current_delivery/)
- [Ten-row experiment progression](results/experiment_progression.csv)
- [Exact seed-42 standalone reproduction check](results/current_delivery/reproduction_verification.json)
- [Original scheduler study and both checkpoint policies](results/warmup_cosine/report.json)

## Current model and results

The classifier takes the last valid LSTM hidden state, with dropout 0.5 and no
L1/L2 penalty. Adam peaks at `1e-3` for the LSTM/classifier and `3e-4` for embeddings.
Training uses batch size 64 for 15 epochs: 1,635 updates, including 50 warmup
updates (`warmup_ratio=0.03`). Cosine decay ends at `1e-5` and `3e-6`, respectively.

The retained improvement sequence uses the same three seeds and epoch-15 endpoint:

| LSTM h128 setting | Test accuracy % |
| --- | ---: |
| Random 128d embeddings, dropout 0.5 | 77.85 ± 1.08 |
| GloVe 6B 300d, fine-tuned | 80.63 ± 0.62 |
| + Lower embedding learning rate (`3e-4`) | 82.32 ± 0.22 |
| + Warmup and cosine decay — current delivery | **83.05 ± 0.75** |

TF-IDF unigram/bigram NB and LR score 81.88% and 79.68% on the same test split.
These are single fitted baselines. The GloVe step changes both initialization and
embedding dimension; it is not an isolated estimate of pretraining alone.

Validation-BCE patience-3 stopping replay is a separate supplement: the scheduled
model scores **81.71% ± 0.98%** on test. That study's frozen validation selection
chooses `fixed_lr`; warmup/cosine must not be described as its validation winner.
All 15 epochs were actually trained. Repeated use of the same test set makes the
follow-up comparisons exploratory; seed SDs are not confidence intervals.

## Reproduce the final configuration

```bash
pip install -r requirements-experiments.txt
python -m unittest discover -s tests -v
# Only if the shared data CSVs are absent:
python src/data.py
# Only if the official GloVe text file is absent:
python src/download_glove.py \
  --archive-url https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip \
  --member glove.6B.300d.txt
python src/run_final.py \
  --embedding-path data/pretrained/glove.6B.300d.txt \
  --output-dir results/final_repro --device auto --num-threads 4 \
  --seeds 42 43 44
```

Use a fresh output directory. The final runner trains the frozen configuration
without historical run directories or control checkpoints. It saves every epoch,
records validation-only stopping decisions before test evaluation, then reports
epoch 15 and the stopping supplement separately. An unchanged-vector, train-only
vocabulary subset of the official GloVe file is also accepted. The delivery
guide includes the optional filtering command and output details.

## Data and prediction interface

The shared CSVs come from [SetFit/sst2](https://huggingface.co/datasets/SetFit/sst2):
6,920 train, 872 validation and 1,821 test sentences, with labels 0/1 for
negative/positive. Training alone defines the 7,142-token vocabulary. See the
[dataset analysis and visualization](results/data_analysis/dataset_overview.png)
and [analysis data](results/data_analysis/analysis.json).

Use [current canonical predictions](results/current_delivery/canonical_preds/)
for the handoff. `preds_lstm.csv` is seed 42, epoch 15, in unchanged test-row order,
with columns `text,label,pred`. Its test accuracy is **83.91%**, distinct from the
three-seed mean. `lstm_probabilities.csv` contains probabilities; NB/LR and
historical RNN predictions are also included.

```bash
python src/error_analysis.py \
  --predictions-dir results/current_delivery/canonical_preds \
  --output-dir results/current_delivery/error_analysis
```

Large pretrained vectors, trained checkpoints and raw run directories are
excluded from Git; the repository includes readable reports, figures, provenance
and reproduction code.

## Historical experiments

The [original fixed-15 report](results/b_fixed15/HANDOFF_TO_C.md) and
[original protocol](docs/FIXED15_EXPERIMENTS.md) preserve the earlier random-128d
embedding study, including its validation-selected L1 model. That L1 selection is
historical and is not the current model. Pooling, frozen embeddings, Dolma,
width/depth and deeper-model scheduler experiments remain available through the
[current guide's experiment index](docs/CURRENT_DELIVERY.md#historical-experiments-and-unadopted-variants).
The two-LSTM/two-FC scheduled model did not improve the current epoch-15 result,
so the delivery retains one LSTM layer and one classifier layer.
