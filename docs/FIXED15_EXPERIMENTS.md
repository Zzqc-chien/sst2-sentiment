# Fixed 15 epoch staged study

This protocol replaces early stopping with exactly 15 full training epochs for
every run. Each run sees the same 6,920 training examples 15 times and performs
1,635 Adam updates (batch size 64, no gradient accumulation). The primary model
is the checkpoint after epoch 15. The checkpoint with the best validation
accuracy, breaking ties by validation BCE, is retained as a separate diagnostic.

## Shared settings

Reuse the existing train/validation/test split, train-only vocabulary, lowercase
whitespace tokenizer, learned 128-dimensional embedding, single unidirectional
recurrent layer, packed sequences, and last valid hidden-state classifier.
Adam learning rate is 0.001, gradient clipping is 1, and the output dropout is
applied before the classifier. No learning-rate search or schedule is added.

Run selection configurations with seeds 42, 43, and 44. Report their means and
sample standard deviations. Use identical initial embedding weights and data
orders within a seed wherever model shapes permit. Epoch counts and update
counts are fixed; parameters, FLOPs, and runtime can differ.

## Validation-led stages

1. Retrain the five original configurations: RNN-128, RNN-304, and LSTM-128 with
   output dropout 0, 0.2, or 0.5. The two RNNs have no dropout. Select the LSTM
   dropout using mean epoch-15 validation accuracy across the three seeds.
2. Fix that dropout and compare LSTM hidden widths 32, 64, 128, 256, and 512.
   Reuse the matching LSTM-128 run from stage 1. Keep embedding dimension 128.
3. Fix the chosen width and dropout. Compare no L1/L2 with L1 and L2 strengths
   1e-6, 1e-5, 1e-4, and 1e-3. Reuse the unregularized size-study winner as the
   control. Only one of L1 or L2 is active in a run.

Every selection uses mean final validation accuracy, then lower mean final
validation BCE, fewer non-embedding parameters, then configuration ID. Round
accuracy to 12 decimal places solely to remove floating-point artifacts for
equal integer totals. Test performance never determines a stage decision.
The registry and all decisions are stored in `configs.json` and `stages.json`.

The stages select dropout, then width, then regularization conditionally. They
do not constitute an exhaustive joint grid search over all combinations.

## Explicit regularization

Regularize the recurrent layer and classifier weight matrices. Exclude embedding
weights and all biases. Embedding dimension and its training method are held
constant while this ablation focuses on the recurrent encoder and classifier.
Record both total and non-embedding parameter counts.

The objectives use a sample-mean binary cross entropy and a sum over the selected
scalar weights W:

- L1: `BCE + lambda * sum(abs(W))`.
- L2: `BCE + lambda / 2 * sum(W ** 2)`.

Adam has zero weight decay. L2 is an explicit loss penalty, not AdamW's decoupled
weight decay. Penalty terms are not divided by the parameter count or batch size.
The width is fixed within the regularization stage. Report penalty scope and
normalization with coefficients so the experiment can be reproduced.

Log online BCE, penalty, and total objective separately. Training and validation
curves use full-split evaluation-mode BCE without penalty, making comparisons
across dropout and regularization settings meaningful. Gradient norms are measured
before clipping on the total optimized objective. L1 with ordinary Adam does not
guarantee exact zero weights; a near-zero statistic must declare its threshold.

## Confirmation and test reporting

Freeze the final configuration before test evaluation. Train the final
configuration and its matching no-L1/L2 control with two additional seeds,
45 and 46. If those configurations are identical, train them only once. Do not
change hyperparameters based on these confirmation seeds. Keep the original
three-seed search summary and the five-seed confirmation summary separate.

Defer test prediction until every stage and confirmation run finishes. Then
evaluate final-epoch and best-validation checkpoints for all runs. Use the
final-epoch results as primary. The test split has already appeared in the prior
early-stopping study; this is an exploratory follow-up, not a fresh unseen
benchmark or an independent replication of hyperparameter selection.

Publish the final selected LSTM's epoch-15 seed-42 predictions and the epoch-15
RNN-128 seed-42 predictions using the shared `text,label,pred` interface. Archive
the previous shared outputs. Save all seeds' probabilities and row IDs within
their run directories. Reuse the original negation rule and report its 371-example
test subset alongside overall performance.

The staged study is stored separately under `results/b_fixed15`. The previous
early-stopping results remain under `results/b`, and its delivery archive retains
the previous implementation and artifacts.
