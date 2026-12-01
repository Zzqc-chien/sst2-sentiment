# Current Delivery: SST-2 Single-Layer LSTM

The user-confirmed final model has **one LSTM layer and one FC layer, with hidden size 128**. It uses fine-tuned GloVe 6B 300d embeddings, a lower embedding learning rate, and a warmup/cosine schedule. The primary endpoint is the checkpoint after **15 complete training epochs**. Across seeds 42/43/44, validation accuracy is **81.57% ± 0.29%** and test accuracy is **83.05% ± 0.75%**.

This is the currently adopted configuration and delivery endpoint. Historical validation decisions, early-stopping supplements, and unsuccessful variants retain their original records; they do not establish that warmup/cosine wins under every selection policy.

## Reading Order and File Index for C

| Purpose | Current file |
| --- | --- |
| Final configuration | [final_config.json](../results/current_delivery/final_config.json) |
| Summary and per-seed results | [summary.csv](../results/current_delivery/summary.csv), [runs.csv](../results/current_delivery/runs.csv) |
| Ten-row progression from TF-IDF to the current model | [Delivery copy](../results/current_delivery/experiment_progression.csv), [source table](../results/experiment_progression.csv) |
| Canonical LSTM predictions | [preds_lstm.csv](../results/current_delivery/canonical_preds/preds_lstm.csv) |
| LSTM probabilities | [lstm_probabilities.csv](../results/current_delivery/canonical_preds/lstm_probabilities.csv) |
| Two TF-IDF baseline predictions | [preds_nb.csv](../results/current_delivery/canonical_preds/preds_nb.csv), [preds_lr.csv](../results/current_delivery/canonical_preds/preds_lr.csv) |
| Historical RNN control predictions | [preds_rnn.csv](../results/current_delivery/canonical_preds/preds_rnn.csv): RNN h128, seed 42, epoch 15 |
| Recorded learning-rate curves | [PNG](../results/current_delivery/figures/lr_schedule.png), [PDF](../results/current_delivery/figures/lr_schedule.pdf) |
| Per-epoch train/validation/test curves | [PNG](../results/current_delivery/figures/epoch_curves.png), [PDF](../results/current_delivery/figures/epoch_curves.pdf) |
| Exact standalone reproduction check | [reproduction_verification.json](../results/current_delivery/reproduction_verification.json): seed-42 weights, training trajectories, and predictions exactly match the original experiment |
| Error analysis of current predictions | [negation_summary.csv](../results/current_delivery/error_analysis/negation_summary.csv), [negation_accuracy.png](../results/current_delivery/error_analysis/negation_accuracy.png) |
| Subgroup analysis and examples | [subgroup_summary.csv](../results/current_delivery/subgroup_analysis/subgroup_summary.csv), [subgroup_accuracy.png](../results/current_delivery/subgroup_analysis/subgroup_accuracy.png), [examples.csv](../results/current_delivery/subgroup_analysis/examples.csv) |
| Sources, environment, and file hashes | [provenance.json](../results/current_delivery/provenance.json), [inventory.json](../results/current_delivery/inventory.json) |
| Standalone reproduction entry point | [src/run_final.py](../src/run_final.py), [pinned dependencies](../requirements-experiments.txt) |
| Dataset statistics and visualization | [analysis.json](../results/data_analysis/analysis.json), [dataset_overview.png](../results/data_analysis/dataset_overview.png) |

Start with `results/current_delivery/`. Its `summary.csv` distinguishes `epoch15_primary` from `bce_early_stop_supplement`; the 6 rows in `runs.csv` represent 3 seeds × 2 endpoints, rather than 6 independent training runs. `final_config.json` uses the trainer-compatible `{final_lstm: configuration}` mapping and a portable repository-relative embedding path. Other experiment directories provide historical evidence; their same-named prediction files must not replace the current canonical predictions. The canonical LSTM file always uses **seed 42, epoch 15**, without choosing a seed by test performance. Its test accuracy is **83.91%**, distinct from the three-seed mean.

## Dataset and Pretrained Embedding Sources

[src/data.py](../src/data.py) downloads [SetFit/sst2](https://huggingface.co/datasets/SetFit/sst2) from Hugging Face and preserves its existing train/validation/test splits: **6,920 / 872 / 1,821** sentences. Label `0` means negative and `1` means positive. The data are not re-split, and this study does not use the larger alternative SST-2 training set containing phrase-level examples.

Preprocessing lowercases text and splits it on whitespace. Only training text defines the vocabulary, using `min_freq=2` and a cap of 20,000; the actual vocabulary has **7,142** entries, including PAD and UNK. The maximum length is 128, and no sentence in these data reaches that limit. Packed sequences exclude padding from recurrent computation. See the [dataset analysis directory](../results/data_analysis/) for lengths, label distributions, and duplicate statistics.

Embeddings come from `glove.6B.300d.txt` in the official [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) archive `glove.6B.zip`: approximately 6B pretraining tokens, 400,000 original vocabulary entries, and 300 dimensions per word. These are existing general-purpose pretrained vectors; this project did not design or run an additional language pretraining task.

To reduce loading time, local experiments use the training-vocabulary subset `data/pretrained/glove.6B.300d.task-vocab.txt`. Its **7,063** vector lines are copied byte-for-byte from the official file. Filtering neither retrains nor rewrites the vectors and does not use validation/test text. The complete source and filtered subset are distinct files with separate SHA256 hashes; the subset row count is not GloVe's original vocabulary size. The model still uses the 7,142-entry training vocabulary, which pretrained vectors do not expand. Uncovered entries retain their seeded random initialization, PAD remains zero, and embeddings are fine-tuned on the classification task.

## Final Model and Training Settings

| Item | Current configuration |
| --- | --- |
| Model | Unidirectional LSTM, `num_layers=1`, `hidden_size=128` |
| Classifier | `fc_layers=1`, `Linear(128, 1)` producing one logit |
| Embeddings | GloVe 6B 300d, `trainable_embeddings=true` |
| Sentence representation | `pooling=last`: the hidden state of the last valid token |
| Dropout | `p=0.5` on the output state before the classifier; internal recurrent dropout is 0 |
| Loss and optimizer | Mean binary cross entropy (BCE); Adam; no L1/L2 or weight decay |
| Peak learning rates | LSTM/FC `1e-3`; embeddings `3e-4` |
| Schedule | `warmup_cosine`, `warmup_ratio=0.03`, `min_lr_ratio=0.01` |
| Minimum learning rates | LSTM/FC `1e-5`; embeddings `3e-6` |
| Training budget | 15 epochs, batch size 64, 109 updates per epoch, **1,635** updates in total |
| Warmup | First **50** updates; peak learning rates reached at update 50 |
| Gradient clipping | Global gradient norm 1 |
| Reported seeds | 42, 43, 44; report all seeds without choosing the best test seed |
| Parameters | Embeddings **2,142,600**; LSTM **220,160**; FC **129**; total **2,362,889**, all trainable |

Learning rates are set before each `optimizer.step`. For update index `t=1,...,1635`, both parameter groups share one multiplier: `t/50` for the first 50 updates, then `0.01 + 0.99 × (1 + cos(π × (t−50)/1585))/2`. The multiplier is 0.02 at update 1, 1 at update 50, and exactly 0.01 at update 1,635. Check the actual values in `lr_history.csv` and the delivery figures.

## Experiment Progression

All neural results below use **seeds 42/43/44, the epoch-15 endpoint, and mean ± sample SD**, expressed as percentages. Each TF-IDF result comes from one fitted model: it has neither a three-seed SD nor a neural-network epoch endpoint. TF-IDF uses unigrams and bigrams, with hyperparameters selected on validation data.

| Stage | Model or cumulative improvement | Test accuracy % |
| --- | --- | ---: |
| TF-IDF baseline | Naive Bayes | 81.88 |
| TF-IDF baseline | Logistic Regression | 79.68 |
| Initial experiment | RNN h128, random 128d embeddings, dropout 0 | 73.48 ± 1.41 |
| Initial experiment | RNN h304, random 128d embeddings, parameter-matched control | 71.96 ± 1.95 |
| Initial experiment | LSTM h128, random 128d embeddings, dropout 0 | 77.36 ± 1.10 |
| Initial experiment | LSTM h128, random 128d embeddings, dropout 0.2 | 76.51 ± 1.92 |
| Improvement starting point | LSTM h128, random 128d embeddings, dropout 0.5 | 77.85 ± 1.08 |
| Retained improvement 1 | Fine-tuned GloVe 6B 300d embeddings | 80.63 ± 0.62 |
| Retained improvement 2 | Reduce embedding learning rate from `1e-3` to `3e-4` | 82.32 ± 0.22 |
| Retained improvement 3 | Add 50-step warmup and cosine decay to the specified floors | **83.05 ± 0.75** |

[experiment_progression.csv](../results/experiment_progression.csv) records each row's source file, configuration ID, seeds, endpoint, and incremental change. The three retained steps improve mean test accuracy by approximately **+2.78, +1.68, and +0.73 percentage points**. The first step also changes embedding dimension from 128 to 300, so its full gain cannot be attributed causally to pretraining alone. A separate single-seed pilot compares pretrained and random embeddings at the same 100d dimension.

## Endpoint Policy: Fixed 15 Epochs and Early-Stopping Supplement

| Current 1 LSTM / 1 FC model with scheduling | Validation accuracy % | Test accuracy % |
| --- | ---: | ---: |
| **Primary: epoch 15** | **81.57 ± 0.29** | **83.05 ± 0.75** |
| Supplement: validation-BCE early-stopping replay | 81.00 ± 1.53 | 81.71 ± 0.98 |

The predeclared stopping rule counts only a strict decrease in validation BCE as an improvement: `min_delta=0`, `patience=3`, restoring the earlier checkpoint with the lowest validation BCE. Equal BCE retains the earlier epoch. Restored epochs for the three seeds are **3 / 4 / 2**, and replayed stopping epochs are **6 / 7 / 5**. All 15 epochs were actually trained and evaluated to obtain complete trajectories; the replay does not represent actual training-compute savings.

The original scheduler study ranks configurations by mean validation accuracy at the checkpoints chosen by the BCE rule, breaking ties with lower validation BCE. That frozen decision selects **`fixed_lr`**, rather than `warmup_cosine`. The scheduled epoch-15 model is the subsequently user-confirmed delivery configuration; it must not be presented as the winner of the early-stopping validation protocol. The original [selection.json](../results/warmup_cosine/selection.json) and [report.json](../results/warmup_cosine/report.json) are preserved.

Sample SD describes variation across these three training seeds, not a confidence interval. Follow-up experiments repeatedly inspect the same test set, making these improvements exploratory; additional training seeds do not replace fresh test data. Epoch-15 test BCE is approximately 0.825, versus approximately 0.417 for the stopping supplement. Higher classification accuracy therefore does not also imply lower BCE.

## Standalone Reproduction

Run these commands from the repository root. The current entry point requires only the code, three data CSVs, and an official GloVe file; it **does not depend on historical control runs or checkpoints**.

```bash
pip install -r requirements-experiments.txt
python -m unittest discover -s tests -v
```

[requirements-experiments.txt](../requirements-experiments.txt) pins the experiment's Python package versions; [requirements.txt](../requirements.txt) remains the basic dependency entry point. The original experiment used one NVIDIA RTX PRO 6000 Blackwell GPU, 4 CPU threads, and PyTorch 2.7.1+cu128. See the [delivery provenance](../results/current_delivery/provenance.json) for the full environment and source hashes. Cluster absolute paths in historical reports provide provenance only: a fresh clone should use this new entry point and local embedding paths, without depending on those locations. An independent seed-42 execution of the new entry point exactly reproduced all model weights, all 15 epochs of non-timing training history, GPU test metrics, and prediction files; see the [reproduction evidence](../results/current_delivery/reproduction_verification.json). Different software or hardware may produce numerical differences.

If the data are absent, run `python src/data.py`. If the official GloVe 300d file is absent, run:

```bash
python src/download_glove.py \
  --archive-url https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip \
  --member glove.6B.300d.txt
```

The downloader extracts the specified member from the official ZIP, verifies its size and CRC32, and saves provenance and SHA256 metadata. Skip this command if the complete file already exists; the downloader refuses to overwrite an existing file. Optionally, create a faster-loading training-vocabulary subset from the verified complete file:

```bash
python src/download_glove.py \
  --filter-source data/pretrained/glove.6B.300d.txt \
  --asset old300 --dimension 300
```

Train the final configuration:

```bash
python src/run_final.py \
  --embedding-path data/pretrained/glove.6B.300d.txt \
  --output-dir results/final_repro \
  --device auto --num-threads 4 --seeds 42 43 44
```

If you performed the optional filtering step, you may instead set `--embedding-path` to `data/pretrained/glove.6B.300d.task-vocab.txt`. Use a fresh output directory; the default is `results/final_repro`. The entry point fixes the final architecture, 15-epoch budget, and schedule; its CLI exposes only the embedding path, device, CPU threads, seeds, and output directory.

Execution proceeds as follows: fully train every seed, write the validation-only stopping-supplement decisions, then evaluate test data. Outputs include `configs.json`, `protocol.json`, `source_provenance.json`, `selection.json`, `summary.csv`, and `runs.csv`. Each `runs/final_lstm_seedXX/` contains its configuration, training and learning-rate logs, 15 per-epoch checkpoints, test trajectories, and predictions. In this runner's `summary.csv`, `final_epoch` is primary and `validation_bce_early_stop` is supplemental; the legacy best-validation-accuracy checkpoint must not replace either declared endpoint. Reproduction should also check the data, vocabulary, embedding coverage, and training budget.

## Prediction Files and Repository Scope

The canonical `preds_lstm.csv`, `preds_nb.csv`, and `preds_lr.csv` use the three columns `text,label,pred`, preserving all 1,821 rows in the original `data/test.csv` order. `preds_rnn.csv` is the historical RNN h128 control, rather than the current model. LSTM probabilities are stored separately in `lstm_probabilities.csv`, preventing generic `preds_*.csv` tools from treating them as another classifier.

```bash
python src/error_analysis.py \
  --predictions-dir results/current_delivery/canonical_preds \
  --output-dir results/current_delivery/error_analysis
```

This command has been run on all four current prediction files; see [error_analysis/](../results/current_delivery/error_analysis/). It reads the current delivery predictions and writes to a separate directory, avoiding historical same-named files retained under the root `results/` directory.

The GitHub delivery includes code, tests, dataset analysis, summary CSVs, PNG/PDF figures, canonical predictions, and provenance inventories. Large official embedding files, trained weights, and raw per-run directories remain local and are excluded from Git. Reading the reports requires no additional download; loading a trained model for inference requires a local checkpoint or retraining with the commands above. [scripts/prepare_current_delivery.py](../scripts/prepare_current_delivery.py) can regenerate delivery exports from existing local raw runs, with `--copy-checkpoint` additionally copying seed-42 weights. It does not replace `run_final.py` as the training entry point for a fresh clone.

## Historical Experiments and Unadopted Variants

| Experiment | Findings and evidence |
| --- | --- |
| Initial architecture, dropout, and L1/L2 | The [original fixed-15 report](../results/b_fixed15/HANDOFF_TO_C.md) records staged searches with random 128d embeddings. Its validation-selected L1=1e-4 model is historical; the current model has no L1/L2. Do not mix its five-seed results into this three-seed progression table. |
| Pretraining × mean pooling | The [single-seed-42 pilot](../results/pretrained_pooling_seed42/report.json) finds that pretraining helps at 100d, while mean pooling does not improve the fixed-budget result; the current model retains the last valid state. |
| Frozen GloVe | The [freezing control](../results/glove_freeze_seed42/report.json), using seed 42 only, scores below the fine-tuned control at epoch 15; the current model fine-tunes embeddings. |
| Embedding source, dimension, and greater width | [Three-seed scaling](../results/dolma_scaling/report.json) finds no epoch-15 improvement from Dolma or wider hidden states under this setup; retain GloVe 6B and hidden128. |
| Lower embedding learning rate | The [learning-rate and early-stopping study](../results/early_stop_embed_lr/report.json) supports the adopted embedding LR of `3e-4`; fixed-15 and stopping endpoints are reported separately. |
| hidden32 / hidden64 | The [smaller-model study](../results/small_hidden/report.json) does not improve accuracy over hidden128. Embedding parameter count stays unchanged, limiting the total parameter reduction from a smaller recurrent layer. |
| 1/2 LSTM layers × 1/2 FC layers | The [depth 2×2 study](../results/depth_h128/report.json) yields no improvement adopted in the current delivery; both fixed and stopping endpoints remain available. |
| Scheduling with 1 LSTM / 1 FC | The [scheduler study](../results/warmup_cosine/report.json) supplies the current epoch-15 delivery result; the early-stopping validation decision still selects fixed LR. |
| Same schedule with 2 LSTM / 2 FC | The [deeper scheduler study](../results/warmup_cosine_lstm2_fc2/report.json) scores **82.57% ± 0.40%** at epoch 15, below the current shallow model's **83.05% ± 0.75%**, and is not adopted. Its stopping result, 81.53% ± 2.26%, also provides no stable advantage. |

These reports preserve each experiment's actual seed count, controls, selection rules, and verification results. Single-seed pilots provide preliminary evidence only; higher supplemental checkpoint scores under different training settings must not be inserted into the consistently defined epoch-15 progression table.
