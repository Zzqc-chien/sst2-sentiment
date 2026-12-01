# Lightweight GitHub delivery for C

Read the reports, tables and figures directly in the repository. **No ZIP download or checkpoint is required.** This study completed 55 training runs: 51 selection runs and 4 extra-seed confirmation runs. The tables below retain every configuration and seed. Formal model selection uses validation data; test results do not replace the frozen configuration.

## Reading order

1. [Experiment report](HANDOFF_TO_C.md): settings, staged results, conclusions, complete comparisons, diagnostic results and limits of the evidence.
2. [Main three-seed results](summary.csv) and [five-seed robustness table](robustness_5seed.csv): identify the seed group and epoch-15 endpoint when preparing result tables.
3. [Experiment protocol](../../docs/FIXED15_EXPERIMENTS.md): model settings, L1/L2 definitions, selection rules and confirmation seeds.

## Main findings for the report

- At equal hidden width without dropout, the LSTM's epoch-15 test accuracy is 77.36% ± 1.10%, compared with 73.48% ± 1.41% for the RNN and 71.96% ± 1.95% for the wider RNN with approximately matched parameter count. These results use selection seeds 42/43/44.
- Validation selected hidden size 128, dropout 0.5 and L1 coefficient 1e-4 in sequence. Each stage's conclusions depend on earlier selections; the staged search is not an exhaustive joint search over all hyperparameter combinations.
- The selected L1 model's five-seed test accuracy is 77.21% ± 0.75%, compared with 77.86% ± 0.81% for the no-L1/L2 control. The extra confirmation seeds also do not support a stronger L1 model: its validation benefit did not translate into a test-accuracy benefit. Retain the original validation selection and report the control alongside it.
- TF-IDF NB and LR achieve test accuracies of 81.88% and 79.68%, respectively, exceeding these neural models. Both use unigrams and bigrams, which capture local word order.
- L1/L2 do not change nominal parameter count. Near-zero weights do not constitute pruning, and the dense computation used here does not establish reduced FLOPs or faster inference.

Every “±” denotes the sample standard deviation across training seeds, not a confidence interval. The primary endpoint is epoch 15 throughout; the best-validation checkpoint is supplementary. The same test set was used in earlier experiments, so this study is an exploratory follow-up. Extra seeds assess initialization stability.

## Tables and prediction files

| Content | Files | Purpose |
| --- | --- | --- |
| All main experiments | [runs.csv](runs.csv), [summary.csv](summary.csv) | Per-run metrics and three-seed means/SDs for all 51 selection runs, covering all 17 configurations |
| Stage decisions | [stages.json](stages.json), [configs.json](configs.json), [validation_decisions.csv](validation_decisions.csv) | Complete candidate sets, validation rankings and frozen selections |
| Model size | [parameters.csv](parameters.csv) | Separate embedding, recurrent, classifier, non-embedding and total parameter counts |
| Extra-seed confirmation | [confirmation_runs.csv](confirmation_runs.csv), [confirmation_summary.csv](confirmation_summary.csv), [robustness_5seed.csv](robustness_5seed.csv) | Four confirmation runs, separate two-seed results and combined five-seed results; excluded from selection |
| Final/best endpoints | [endpoint_comparison.csv](endpoint_comparison.csv) | Separate epoch-15 primary results and the best-validation checkpoint within 15 epochs |
| Earlier early-stopping comparison | [Per-seed table](early_stopping_vs_fixed15.csv), [summary](early_stopping_vs_fixed15_summary.csv) | Training-budget and checkpoint-policy differences between old best, new final and new best; excluded from this study's selection |
| Regularization effects | [regularization_weight_statistics.csv](regularization_weight_statistics.csv) | Weight norms and near-zero fractions; these do not establish structural pruning or acceleration |
| Negation and sentence length | [subgroup_summary.csv](subgroup_summary.csv), [subgroup_runs.csv](subgroup_runs.csv) | Subgroup accuracies, sample counts and variation across training seeds |
| TF-IDF and canonical predictions | [baseline_comparison_seed42.csv](baseline_comparison_seed42.csv), [canonical_preds/](canonical_preds/) | Per-sentence predictions and comparisons at fixed seed 42, separate from multi-seed means |
| Cases | [error_cases.csv](error_cases.csv) | Both LSTM successes and failures relative to the baselines |

`canonical_preds/preds_lstm.csv` corresponds to the validation-selected L1 model, `preds_rnn.csv` to RNN h128, and `preds_lstm_size_none.csv` to the matched no-L1/L2 LSTM. All use columns `text,label,pred` and preserve original test-row order. `preds_lstm_best_checkpoint_supplement.csv` is only for supplementary best-checkpoint analysis. Canonical neural predictions use fixed seed 42; they do not represent three- or five-seed means, and the seed was not chosen for its test score.

## What the 11 figure pairs show

PNG is convenient for GitHub previews and slides; PDF supports scaling and typesetting. Each pair contains the same figure.

| Figure | PNG | PDF | Interpretation |
| --- | --- | --- | --- |
| Architecture comparison | [Preview](figures/stage1_architecture.png) | [PDF](figures/stage1_architecture.pdf) | RNN/LSTM accuracy at equal width and approximately matched parameter count |
| Architecture learning curves | [Preview](figures/stage1_architecture_learning.png) | [PDF](figures/stage1_architecture_learning.pdf) | Training/validation BCE and accuracy over 15 epochs; faint lines show individual seeds |
| Dropout accuracy | [Preview](figures/stage1_dropout.png) | [PDF](figures/stage1_dropout.pdf) | LSTM dropout p = 0, 0.2 and 0.5 |
| Dropout learning curves | [Preview](figures/stage1_dropout_learning.png) | [PDF](figures/stage1_dropout_learning.pdf) | Training/validation trajectories, overfitting and regularization effects |
| Training gradients | [Preview](figures/stage1_training_gradients.png) | [PDF](figures/stage1_training_gradients.pdf) | Global L2 norm and recurrent-parameter gradient RMS before clipping, for training-dynamics analysis |
| Width and parameter count | [Preview](figures/stage2_size_vs_parameters.png) | [PDF](figures/stage2_size_vs_parameters.pdf) | Hidden sizes 32/64/128/256/512; the horizontal axis is non-embedding parameter count |
| Width learning curves | [Preview](figures/stage2_width_learning.png) | [PDF](figures/stage2_width_learning.pdf) | Learning and generalization trajectories for each width over 15 epochs |
| L1/L2 coefficient sweep | [Preview](figures/stage3_regularization_strength.png) | [PDF](figures/stage3_regularization_strength.pdf) | Validation/test results for all coefficients and the no-penalty control |
| Regularization learning curves | [Preview](figures/stage3_regularization_learning.png) | [PDF](figures/stage3_regularization_learning.pdf) | No penalty and the separately validation-selected L1/L2 candidates; tables contain the full grid |
| Final versus best | [Preview](figures/final_vs_best_checkpoint.png) | [PDF](figures/final_vs_best_checkpoint.pdf) | Primary endpoint and supplementary checkpoint-selection results, kept distinct |
| Time-step gradients | [Preview](figures/temporal_gradients.png) | [PDF](figures/temporal_gradients.pdf) | Hidden/cell gradient diagnostics on fixed long validation sentences, including sample support at each distance |

Global gradient norms alone cannot establish vanishing gradients over time. The time-step diagnostic checks forward equivalence on CPU in float64, interprets LSTM hidden and cell paths separately, and has fewer supporting sentences at longer distances. These figures do not establish a universal causal conclusion.

Check the diagnostics against the [per-seed time-step summary](diagnostics/temporal_gradient_seed_summary.csv), [descriptive summary](diagnostics/temporal_gradient_summary.csv), [samples](diagnostics/temporal_probe_samples.csv) and [protocol](diagnostics/temporal_probe_protocol.json). The [inference timing table](diagnostics/inference_benchmark.csv) and [timing protocol](diagnostics/inference_benchmark_protocol.json) describe only the recorded hardware and input workload.

## Repository contents and local-only materials

The repository includes [training and analysis code](../../src/), the [protocol](../../docs/FIXED15_EXPERIMENTS.md), [16 correctness tests](../../tests/), all result tables above, 11 PNG/PDF figure pairs, diagnostic summaries/protocols/samples and canonical predictions. [verification.json](verification.json) retains the audit results; [experiment.json](experiment.json) and [compute.json](compute.json) record the runtime environment and compute information.

The following remain local and are excluded from this lightweight GitHub delivery:

- Raw `runs/` directories, including epoch/batch logs, complete predictions for each run, and all 110 final/best checkpoints.
- `pipeline.log`, the full earlier `results/b/` experiment directory, and `previous_shared_outputs/` backups.
- Local ZIP archives and their `PACKAGE_CONTENTS.md` and `delivery_manifest.json` files.
- Raw per-time-step gradients in `diagnostics/temporal_gradients.csv`; its summary, seed summary, protocol and samples remain in the repository.

Checkpoints and other required materials can be provided separately for direct model loading or further log inspection. The included code can regenerate complete training artifacts; running only the summarizer or gradient probe requires those artifacts first.

## Reproduce in a new directory

Run from the project root and use a new output directory to preserve the delivered results. `--no-publish` preserves the existing shared predictions.

```bash
pip install -r requirements.txt
python src/data.py  # Only needed if the shared data CSVs are missing.
python -m unittest discover -s tests -v
python src/run_staged.py --output-dir results/b_fixed15_repro --device auto --num-threads 4 --no-publish
```

Run the full training study on a suitable compute node. See the [README](../../README.md) for cluster scripts and environment variables.
