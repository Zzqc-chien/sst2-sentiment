# B handoff: fixed-15-epoch staged RNN/LSTM study

**COMPLETE: all declared staged and confirmation runs are evaluated.**

## Lightweight GitHub delivery

Start with [the delivery guide](GITHUB_DELIVERY.md). GitHub includes the
source code, protocols and 16 correctness tests; aggregate and per-run metric
tables covering all 55 runs (51 selection plus 4 confirmation); all 11 PNG/PDF
figure pairs; diagnostic summaries, protocols and sample information; and the
canonical seed-42 prediction files.

Raw `runs/` directories, all 110 final/best checkpoints, pipeline logs, the full
earlier experiment directory, previous shared-output backups, raw per-time-step
gradient observations, and local ZIP archives/package inventories are retained
locally and **are not included in GitHub**. Checkpoints can be provided separately
if needed. The included code recreates these artifacts by training; running the
summarizer or probe alone requires the omitted local artifacts. Numerical results
and model-selection decisions below are unchanged by the delivery scope.

## Protocol and interpretation

This is an **exploratory, sequential validation-tuning study** on the shared SST-2 splits. The same test set was already evaluated in the previous project experiments. Deferred testing in this staged run separates the current decisions from current test scores, but does not restore an untouched confirmatory test set. “Stable” means consistency across the reported training seeds; it does not guarantee superiority to TF-IDF or statistical significance.

Every run uses exactly **15 epochs and 1,635 optimizer updates**, with early stopping disabled. The final epoch is the primary endpoint for validation ranking, test metrics, learning curves and canonical predictions. The best-validation checkpoint from within those 15 epochs is retained only as a clearly labelled supplementary endpoint; it does not replace the epoch-15 comparison. Shared training settings include Adam, learning rate 0.001, batch size 64, gradient clipping 1, learned 128-dimensional embeddings, and a single unidirectional recurrent layer. Vocabulary and preprocessing are fitted using training data only. Parameters, data/vocabulary/source hashes, initial embeddings within each seed, all 15 epoch records, and every optimizer step are audited before summarization.

The shared train/validation/test splits contain 6,920/872/1,821 rows, and the training vocabulary has 7,142 entries. Classification uses the last valid hidden state; packed sequences exclude padding from recurrent computation. There is no gradient accumulation, and each epoch has 109 optimizer updates. All 55 runs together comprise 825 epochs, 89,925 updates and 5,709,000 training-example presentations over the same 6,920-row training split. Their recorded training loops total 553.5 seconds, including training/validation evaluation, checkpoint saving and logging. Computation used one NVIDIA RTX PRO 6000 Blackwell GPU and four CPU threads in an existing intern-low allocation; see [experiment.json](experiment.json) and [compute.json](compute.json).

Selection seeds: [42, 43, 44]. Configuration ranking is descending **mean final validation accuracy**, then ascending **mean final validation BCE**, **non-embedding parameters**, and **configuration id**. Mean accuracy is rounded to 12 decimal places only for ranking, to remove binary floating-point noise when seed totals are exactly equal. Stage 1 chooses dropout among the declared LSTM candidates; stage 2 freezes dropout and selects width; stage 3 freezes both and selects regularization. Reused configurations refer to the same saved runs rather than independent retrainings. The manifest records the stage dependencies and the exact candidate sets.

L1 and L2 act on encoder and classifier **matrix weights only**; embeddings and biases are excluded. The objectives are `BCE + λ Σ|w|` for L1 and `BCE + (λ/2) Σw²` for L2. These are unnormalized sums, so coefficient strength depends on parameter count. Adam uses no weight decay. Training and validation `loss` curves are evaluation-mode **BCE only**, while online objective/penalty columns separately record regularized optimization. Therefore the plotted BCE curves remain comparable between penalties.

L1/L2 do not change the nominal parameter count. The recorded near-zero weight fraction describes weight values, not pruning or sparse execution. These models still use dense matrices; a higher near-zero fraction does not establish fewer FLOPs or faster inference. `parameters.csv` lists both total and non-embedding parameter counts for each width and regularization configuration.

The tables report **mean ± sample standard deviation across training seeds**. These SDs describe training randomness, not confidence intervals or test-sample uncertainty. This study is staged rather than a full factorial search: conclusions about one dropout, width, or penalty are conditional on the preceding stage's selection.

## stage1: architecture_and_dropout

| Configuration | n | n test evaluated | Final val (%) | Final test (%) | Negation test (%) | Best-checkpoint test (%) [supplement] |
| --- | --- | --- | --- | --- | --- | --- |
| rnn_h128_d0 | 3 | 3 | 73.32 ± 0.65 | 73.48 ± 1.41 | 68.55 ± 1.12 | 73.51 ± 1.97 |
| lstm_h128_d0 | 3 | 3 | 75.23 ± 1.00 | 77.36 ± 1.10 | 72.42 ± 1.02 | 76.92 ± 0.98 |
| rnn_h304_d0 | 3 | 3 | 70.80 ± 2.12 | 71.96 ± 1.95 | 66.04 ± 2.96 | 73.13 ± 1.16 |
| lstm_h128_d02 | 3 | 3 | 75.00 ± 0.20 | 76.51 ± 1.92 | 70.98 ± 4.08 | 76.64 ± 0.58 |
| lstm_h128_d05 | 3 | 3 | 75.88 ± 0.35 | 77.85 ± 1.08 | 71.25 ± 1.58 | 76.70 ± 1.57 |

This fixed-15-epoch study selects dropout 0.5. The earlier early-stopping study selected 0.2 under a different training and selection policy, so its ranking does not transfer directly to this protocol.

## stage2: lstm_width

| Configuration | n | n test evaluated | Final val (%) | Final test (%) | Negation test (%) | Best-checkpoint test (%) [supplement] |
| --- | --- | --- | --- | --- | --- | --- |
| lstm_h128_d05 | 3 | 3 | 75.88 ± 0.35 | 77.85 ± 1.08 | 71.25 ± 1.58 | 76.70 ± 1.57 |
| lstm_h32_d05 | 3 | 3 | 75.34 ± 1.49 | 76.37 ± 1.69 | 71.52 ± 3.39 | 76.83 ± 0.69 |
| lstm_h64_d05 | 3 | 3 | 75.50 ± 0.52 | 77.23 ± 0.44 | 71.79 ± 2.16 | 77.47 ± 0.94 |
| lstm_h256_d05 | 3 | 3 | 74.73 ± 1.67 | 77.47 ± 0.88 | 72.24 ± 0.93 | 76.26 ± 1.22 |
| lstm_h512_d05 | 3 | 3 | 75.80 ± 1.15 | 76.04 ± 0.55 | 70.89 ± 0.27 | 75.42 ± 0.53 |
## stage3: l1_l2

| Configuration | n | n test evaluated | Final val (%) | Final test (%) | Negation test (%) | Best-checkpoint test (%) [supplement] |
| --- | --- | --- | --- | --- | --- | --- |
| lstm_h128_d05 | 3 | 3 | 75.88 ± 0.35 | 77.85 ± 1.08 | 71.25 ± 1.58 | 76.70 ± 1.57 |
| lstm_h128_d05_l1_1e-06 | 3 | 3 | 75.84 ± 1.20 | 77.48 ± 0.52 | 71.88 ± 1.56 | 75.84 ± 1.39 |
| lstm_h128_d05_l1_1e-05 | 3 | 3 | 76.15 ± 0.83 | 77.98 ± 1.29 | 72.15 ± 1.33 | 78.18 ± 1.16 |
| lstm_h128_d05_l1_1e-04 | 3 | 3 | 76.80 ± 1.40 | 77.01 ± 0.66 | 71.34 ± 1.38 | 76.99 ± 0.61 |
| lstm_h128_d05_l1_1e-03 | 3 | 3 | 68.12 ± 14.90 | 67.49 ± 15.31 | 59.66 ± 19.92 | 68.22 ± 13.05 |
| lstm_h128_d05_l2_1e-06 | 3 | 3 | 76.19 ± 0.40 | 77.83 ± 0.98 | 72.42 ± 1.56 | 78.29 ± 0.75 |
| lstm_h128_d05_l2_1e-05 | 3 | 3 | 75.84 ± 0.35 | 77.56 ± 1.43 | 71.79 ± 1.33 | 76.19 ± 1.10 |
| lstm_h128_d05_l2_1e-04 | 3 | 3 | 75.92 ± 0.61 | 77.47 ± 0.63 | 72.87 ± 1.79 | 77.27 ± 1.76 |
| lstm_h128_d05_l2_1e-03 | 3 | 3 | 75.99 ± 0.13 | 76.51 ± 0.18 | 68.91 ± 1.09 | 77.80 ± 0.23 |

## Audited validation decisions

| stage_id | decision | config_id | validation_rank | selected | declared_selected | final_val_accuracy_mean | final_val_loss_mean | non_embedding_params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stage1 | dropout | lstm_h128_d05 | 1 | True | True | 0.7587920489296636 | 1.6033188997787802 | 132225 |
| stage1 | dropout | lstm_h128_d0 | 2 | False | False | 0.7522935779816514 | 1.6270348362237306 | 132225 |
| stage1 | dropout | lstm_h128_d02 | 3 | False | False | 0.75 | 1.6151703184168635 | 132225 |
| stage2 | size | lstm_h128_d05 | 1 | True | True | 0.7587920489296636 | 1.6033188997787802 | 132225 |
| stage2 | size | lstm_h512_d05 | 2 | False | False | 0.7580275229357798 | 1.6620940272596634 | 1315329 |
| stage2 | size | lstm_h64_d05 | 3 | False | False | 0.7549694189602446 | 1.4887185694609943 | 49729 |
| stage2 | size | lstm_h32_d05 | 4 | False | False | 0.7534403669724771 | 1.3046870508689763 | 20769 |
| stage2 | size | lstm_h256_d05 | 5 | False | False | 0.7473241590214067 | 1.7366043026658735 | 395521 |
| stage3 | regularization | lstm_h128_d05_l1_1e-04 | 1 | True | True | 0.7679663608562691 | 1.0832696857802364 | 132225 |
| stage3 | regularization | lstm_h128_d05_l2_1e-06 | 2 | False | False | 0.7618501529051988 | 1.5982692671842895 | 132225 |
| stage3 | regularization | lstm_h128_d05_l1_1e-05 | 3 | False | False | 0.7614678899082569 | 1.5059432137632225 | 132225 |
| stage3 | regularization | lstm_h128_d05_l2_1e-03 | 4 | False | False | 0.7599388379204893 | 1.2320267388580044 | 132225 |
| stage3 | regularization | lstm_h128_d05_l2_1e-04 | 5 | False | False | 0.7591743119266056 | 1.5102223008415383 | 132225 |
| stage3 | regularization | lstm_h128_d05 | 6 | False | False | 0.7587920489296636 | 1.6033188997787802 | 132225 |
| stage3 | regularization | lstm_h128_d05_l1_1e-06 | 7 | False | False | 0.7584097859327218 | 1.5432694038484438 | 132225 |
| stage3 | regularization | lstm_h128_d05_l2_1e-05 | 8 | False | False | 0.7584097859327216 | 1.659833332085099 | 132225 |
| stage3 | regularization | lstm_h128_d05_l1_1e-03 | 9 | False | False | 0.6811926605504587 | 0.5828170521179107 | 132225 |

## Observations from the saved outputs

- At equal hidden width 128, the epoch-15 LSTM minus RNN mean test difference is +3.88 percentage points.
- At approximately matched non-embedding parameter count, the epoch-15 LSTM minus RNN difference is +5.40 percentage points.
- The validation-selected final configuration is `lstm_h128_d05_l1_1e-04`; its three-selection-seed final-epoch mean test accuracy is 77.01%.
- The saved TF-IDF NB baseline is 81.88%; the selected neural mean minus this baseline is -4.87 percentage points (descriptive comparison).
- The saved TF-IDF LR baseline is 79.68%; the selected neural mean minus this baseline is -2.67 percentage points (descriptive comparison).

## Frozen regularization choice versus the no-penalty control

Selected configuration: `lstm_h128_d05_l1_1e-04`. Matched no-penalty control: `lstm_h128_d05`. The mean ± sample SD figures below always use the final epoch.

| Seed group | Seeds | Selected validation (%) | Selected test (%) | No penalty validation (%) | No penalty test (%) | Selected − control test (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| Selection seeds | 42, 43, 44 | 76.80 ± 1.40 | 77.01 ± 0.66 | 75.88 ± 0.35 | 77.85 ± 1.08 | -0.84 |
| Extra confirmation seeds | 45, 46 | 75.86 ± 1.05 | 77.51 ± 1.05 | 75.40 ± 0.24 | 77.87 ± 0.54 | -0.36 |
| All frozen-configuration seeds | 42, 43, 44, 45, 46 | 76.42 ± 1.23 | 77.21 ± 0.75 | 75.69 ± 0.38 | 77.86 ± 0.81 | -0.65 |

The validation-selected penalty does **not** improve mean final-epoch test accuracy over the no-penalty control in any displayed seed group. Its validation advantage did not translate into a test-accuracy benefit, and the extra-seed check does not support calling the selected L1/L2 model stronger. This is a result for this dataset and training protocol, not evidence that regularization is universally harmful. The recorded validation selection remains unchanged. Test or confirmation scores are not used to replace the selected configuration; the control remains a reported comparison.

L1 does shrink the targeted matrix weights: across five seeds, the mean fraction with absolute value below 1e-3 rises from approximately 0.93% to 83.20%, while mean test BCE falls from 1.456 to 1.009. These changes do not improve mean test accuracy and do not imply pruning or faster dense execution. The recorded values are in [robustness_5seed.csv](robustness_5seed.csv).

## Parameter accounting

| config_id | embedding_params | recurrent_params | classifier_params | non_embedding_params | total_params |
| --- | --- | --- | --- | --- | --- |
| rnn_h128_d0 | 914176 | 33024 | 129 | 33153 | 947329 |
| lstm_h128_d0 | 914176 | 132096 | 129 | 132225 | 1046401 |
| rnn_h304_d0 | 914176 | 131936 | 305 | 132241 | 1046417 |
| lstm_h128_d02 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h32_d05 | 914176 | 20736 | 33 | 20769 | 934945 |
| lstm_h64_d05 | 914176 | 49664 | 65 | 49729 | 963905 |
| lstm_h256_d05 | 914176 | 395264 | 257 | 395521 | 1309697 |
| lstm_h512_d05 | 914176 | 1314816 | 513 | 1315329 | 2229505 |
| lstm_h128_d05_l1_1e-06 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05_l1_1e-05 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05_l1_1e-04 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05_l1_1e-03 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05_l2_1e-06 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05_l2_1e-05 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05_l2_1e-04 | 914176 | 132096 | 129 | 132225 | 1046401 |
| lstm_h128_d05_l2_1e-03 | 914176 | 132096 | 129 | 132225 | 1046401 |

Shared embeddings are counted separately from recurrent/classifier weights. Same-width RNN/LSTM comparison and parameter-matched RNN/LSTM comparison answer different questions. Parameter matching changes representation width. Equal epochs control data exposure and update count, not FLOPs or wall time. Training time includes the recorded implementation's evaluation and logging and should not be interpreted as a hardware-independent cost.

## Final versus best-validation checkpoint

`endpoint_comparison.csv` explicitly separates the final-epoch primary metrics from the within-run best-validation-checkpoint supplement. `figures/final_vs_best_checkpoint.png` displays selected architecture/stage winners. An apparent improvement from choosing a checkpoint should be described as checkpoint selection, not an effect of width, dropout or L1/L2.

The old early-stopping study and the new epoch-15 endpoint also differ in training budget and checkpoint-selection policy. `early_stopping_vs_fixed15.csv` pairs seeds for the original five configurations; `early_stopping_vs_fixed15_summary.csv` gives their means and sample SDs. Columns distinguish **old early-stop best checkpoint**, **new epoch-15 final checkpoint**, and **new within-15-epoch best-validation checkpoint**. These test comparisons are explanatory supplements and never enter staged selection. 15 paired seed/configuration records passed matching dataset and vocabulary provenance.

## Canonical predictions and TF-IDF comparison

The saved test set has 1821 examples. Canonical neural predictions use **fixed seed 42 and the final epoch**; they are separate from the three-seed means above. The included [canonical prediction directory](canonical_preds/) contains the selected LSTM, RNN and matching no-penalty LSTM. Its best-checkpoint supplement has a separate filename. The summarizer writes this directory; publication of the team's root prediction files is a separate runner step. Previous shared-output backups are retained locally and are excluded from GitHub.

| model | seed | endpoint | all_n | all_accuracy | negation_n | negation_accuracy | no_negation_n | no_negation_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nb | nan | TF-IDF baseline | 1821 | 81.88% | 371 | 77.09% | 1450 | 83.10% |
| lr | nan | TF-IDF baseline | 1821 | 79.68% | 371 | 75.74% | 1450 | 80.69% |
| lstm | 42.0 | final_epoch | 1821 | 76.33% | 371 | 72.51% | 1450 | 77.31% |
| rnn | 42.0 | final_epoch | 1821 | 74.79% | 371 | 67.65% | 1450 | 76.62% |
| lstm_size_none | 42.0 | final_epoch | 1821 | 78.86% | 371 | 70.62% | 1450 | 80.97% |

The existing NB/LR baselines use TF-IDF **unigrams and bigrams**, so they can capture local expressions such as “not good.” The shared lexical negation regex is `\b(not|no|never|nothing|none|nobody|neither|nor|cannot|without)\b|n't`. `subgroup_summary.csv` gives sample counts and final-epoch scores for negation/non-negation and whitespace-token length groups. A lexical negation subset does not prove semantic understanding of negation. `error_cases.csv` includes both successes and failures relative to the two baselines, using the first cases in original test order within each category.

## Extra-seed robustness check

Confirmation configurations: ['lstm_h128_d05_l1_1e-04', 'lstm_h128_d05']; extra seeds: [45, 46]. These runs are excluded from all hyperparameter decisions and the main three-seed tables. `confirmation_summary.csv` isolates the extra seeds; `robustness_5seed.csv` combines the original and extra seeds only for the frozen final configuration and its declared no-penalty control. The combined table below reports actual available counts; it is not a new selection procedure.

| Configuration | n | n test evaluated | Final val (%) | Final test (%) | Negation test (%) | Best-checkpoint test (%) [supplement] |
| --- | --- | --- | --- | --- | --- | --- |
| lstm_h128_d05 | 5 | 5 | 75.69 ± 0.38 | 77.86 ± 0.81 | 71.86 ± 1.69 | 76.86 ± 1.13 |
| lstm_h128_d05_l1_1e-04 | 5 | 5 | 76.42 ± 1.23 | 77.21 ± 0.75 | 71.81 ± 1.18 | 77.81 ± 1.25 |

## Gradient evidence

`figures/stage1_training_gradients.png` compares the no-dropout, no-penalty same-width models before clipping. Curves use a 31-step rolling median; bands are ±1 seed SD. Recurrent gradient RMS reduces the mechanical effect of parameter count. Global parameter-gradient norms depend on convergence, batches, loss scaling and parameterization, and do not alone demonstrate temporal vanishing gradients. Regularized objective gradients also include penalty gradients, so their magnitude should not be interpreted as evidence of improved memory. A temporal-gradient probe, if produced separately, must distinguish LSTM hidden and cell paths and document its state normalization and sample support.

LSTM hidden-state gradients do not contain every path directly along the cell states, so hidden-state decay alone cannot establish worse overall gradient propagation or memory. Hidden and cell gradients are normalized within their own state paths and must be interpreted separately. Any diagnostics below use the checkpoint role declared in their own protocol; the staged runner requests the final-epoch checkpoint.

## Time-step gradient diagnostic

The probe uses 32 fixed validation examples with whitespace-token lengths 36–47, across seeds [42, 43, 44]. The maximum absolute forward-equivalence error between the probe and the trained encoder is `7.993605777301127e-15`. This diagnostic evaluates the saved checkpoint weights on `cpu` in `torch.float64` for numerical stability. The training and test-prediction results retain their original recorded precision; inference timing is measured separately. Examples are chosen from long, untruncated validation sentences, so this is a targeted diagnostic rather than an estimate for the full test distribution. Each seed first contributes its median across sentences; the table shows the median and min–max range of those seed medians. The figure uses the same aggregation and includes the number of contributing sentences at every distance. The shared normalization and support rule are recorded in `diagnostics/temporal_probe_protocol.json`. Seed ranges are descriptive, not confidence intervals.

| state | config_id | distance_to_end | n_seeds | n_sentences | median | seed_min | seed_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hidden | lstm_h128_d0 | 0 | 3 | 32 | 1 | 1 | 1 |
| hidden | lstm_h128_d0 | 5 | 3 | 32 | 0.775 | 0.612 | 0.821 |
| hidden | lstm_h128_d0 | 10 | 3 | 32 | 0.553 | 0.459 | 0.63 |
| hidden | lstm_h128_d0 | 20 | 3 | 32 | 0.324 | 0.246 | 0.364 |
| hidden | lstm_h128_d0 | 30 | 3 | 32 | 0.213 | 0.207 | 0.261 |
| hidden | lstm_h128_d0 | 46 | 3 | 1 | 0.515 | 0.293 | 1.31 |
| hidden | rnn_h128_d0 | 0 | 3 | 32 | 1 | 1 | 1 |
| hidden | rnn_h128_d0 | 5 | 3 | 32 | 1.32 | 0.998 | 1.66 |
| hidden | rnn_h128_d0 | 10 | 3 | 32 | 0.607 | 0.205 | 0.764 |
| hidden | rnn_h128_d0 | 20 | 3 | 32 | 0.0694 | 0.065 | 0.205 |
| hidden | rnn_h128_d0 | 30 | 3 | 32 | 0.014 | 0.00468 | 0.0457 |
| hidden | rnn_h128_d0 | 46 | 3 | 1 | 0.0361 | 0.00368 | 0.0437 |
| cell | lstm_h128_d0 | 0 | 3 | 32 | 1 | 1 | 1 |
| cell | lstm_h128_d0 | 5 | 3 | 32 | 1.69 | 1.4 | 1.94 |
| cell | lstm_h128_d0 | 10 | 3 | 32 | 1.42 | 1.23 | 1.74 |
| cell | lstm_h128_d0 | 20 | 3 | 32 | 0.809 | 0.681 | 1.06 |
| cell | lstm_h128_d0 | 30 | 3 | 32 | 0.582 | 0.472 | 0.596 |
| cell | lstm_h128_d0 | 46 | 3 | 1 | 1.14 | 0.45 | 2.29 |

Selected distances are shown above; all distances remain in `diagnostics/temporal_gradient_summary.csv`. See `figures/temporal_gradients.png` and `.pdf`. Gradient ratios describe these trained models and examples; they do not establish a universal ordering between architectures.

## Measured inference efficiency

| config_id | seed | batch_size | median_ms | q25_ms | q75_ms | sentences_per_second | device | dtype | num_threads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rnn_h128_d0 | 42 | 1 | 0.393 | 0.388 | 0.400 | 2547.390 | cuda | torch.float32 | 4 |
| rnn_h128_d0 | 42 | 64 | 0.733 | 0.719 | 0.750 | 87349.109 | cuda | torch.float32 | 4 |
| lstm_h128_d0 | 42 | 1 | 0.345 | 0.341 | 0.351 | 2899.122 | cuda | torch.float32 | 4 |
| lstm_h128_d0 | 42 | 64 | 0.711 | 0.708 | 0.722 | 89963.283 | cuda | torch.float32 | 4 |
| rnn_h304_d0 | 42 | 1 | 0.367 | 0.364 | 0.372 | 2728.398 | cuda | torch.float32 | 4 |
| rnn_h304_d0 | 42 | 64 | 0.704 | 0.701 | 0.709 | 90901.018 | cuda | torch.float32 | 4 |
| lstm_h128_d02 | 42 | 1 | 0.360 | 0.351 | 0.377 | 2779.429 | cuda | torch.float32 | 4 |
| lstm_h128_d02 | 42 | 64 | 0.714 | 0.709 | 0.720 | 89575.380 | cuda | torch.float32 | 4 |
| lstm_h128_d05 | 42 | 1 | 0.346 | 0.343 | 0.351 | 2892.858 | cuda | torch.float32 | 4 |
| lstm_h128_d05 | 42 | 64 | 0.710 | 0.706 | 0.714 | 90204.363 | cuda | torch.float32 | 4 |
| lstm_h32_d05 | 42 | 1 | 0.347 | 0.343 | 0.351 | 2880.359 | cuda | torch.float32 | 4 |
| lstm_h32_d05 | 42 | 64 | 0.712 | 0.702 | 0.715 | 89919.595 | cuda | torch.float32 | 4 |
| lstm_h64_d05 | 42 | 1 | 0.344 | 0.341 | 0.348 | 2906.938 | cuda | torch.float32 | 4 |
| lstm_h64_d05 | 42 | 64 | 0.795 | 0.791 | 0.800 | 80500.917 | cuda | torch.float32 | 4 |
| lstm_h256_d05 | 42 | 1 | 0.347 | 0.342 | 0.353 | 2885.581 | cuda | torch.float32 | 4 |
| lstm_h256_d05 | 42 | 64 | 0.747 | 0.746 | 0.751 | 85665.493 | cuda | torch.float32 | 4 |
| lstm_h512_d05 | 42 | 1 | 0.344 | 0.341 | 0.350 | 2905.605 | cuda | torch.float32 | 4 |
| lstm_h512_d05 | 42 | 64 | 0.832 | 0.825 | 0.843 | 76961.279 | cuda | torch.float32 | 4 |
| lstm_h128_d05_l1_1e-04 | 42 | 1 | 0.347 | 0.344 | 0.350 | 2884.100 | cuda | torch.float32 | 4 |
| lstm_h128_d05_l1_1e-04 | 42 | 64 | 0.711 | 0.709 | 0.717 | 89970.968 | cuda | torch.float32 | 4 |

Timing scope: Wall time of model forward, including packing and framework dispatch; input tensors already resident

Excluded: ['model loading', 'CSV reading', 'tokenization', 'host-to-device input transfer']

Times use the same machine, fixed input batches and predeclared seed, with warm-up and repeated measurements. GPU work is synchronized. These are implementation-specific timings, not matched-FLOPs or matched-time training experiments. Single-sentence latency and batched throughput answer different deployment questions. Complete inputs, hardware, warm-up and repeat settings are in `diagnostics/inference_benchmark_protocol.json`.

## Deliverables for C

- [Delivery guide](GITHUB_DELIVERY.md): reading order, figure index and exact scope.
- [stages.json](stages.json), [configs.json](configs.json), [validation_decisions.csv](validation_decisions.csv): candidate sets, frozen decisions and reproducible ranking.
- [runs.csv](runs.csv), [summary.csv](summary.csv), `stage*_summary.csv`, [parameters.csv](parameters.csv): all 51 primary selection-seed runs and model size.
- [endpoint_comparison.csv](endpoint_comparison.csv): final primary endpoint versus best-checkpoint supplement.
- [early_stopping_vs_fixed15.csv](early_stopping_vs_fixed15.csv) and [its summary](early_stopping_vs_fixed15_summary.csv): previous-study checkpoint/budget context, excluded from selection.
- [confirmation_runs.csv](confirmation_runs.csv), [confirmation_summary.csv](confirmation_summary.csv), [robustness_5seed.csv](robustness_5seed.csv): all 4 extra-seed runs and the combined five-seed checks, kept separate from selection.
- [canonical_preds/](canonical_preds/), [baseline_comparison_seed42.csv](baseline_comparison_seed42.csv), [subgroup_summary.csv](subgroup_summary.csv), [error_cases.csv](error_cases.csv): predictions, subsets and cases.
- [regularization_weight_statistics.csv](regularization_weight_statistics.csv): L1/L2 weight-size and near-zero statistics; these do not imply pruning or sparse execution.
- [figures/](figures/): all 11 PNG/PDF pairs covering learning curves, architecture/dropout, width/parameter, regularization, checkpoint and gradient comparisons.
- [diagnostics/](diagnostics/): inference summaries and temporal-gradient summaries, seed summaries, protocols and sample information. The large raw `temporal_gradients.csv` is local-only.

Local-only reproducibility materials include each run's configuration, epoch and
batch-gradient logs, training/test metrics, full predictions and checkpoints.
These are not present in the lightweight repository; aggregate tables above
preserve results for every run. Checkpoints can be supplied separately, and the
source code can regenerate the full local study. Local ZIPs, their
`PACKAGE_CONTENTS.md`/`delivery_manifest.json`, and old-result backups are not
required to read this GitHub handoff and are excluded from it.

Missing or unevaluated run ids for this invocation: `[]`.
