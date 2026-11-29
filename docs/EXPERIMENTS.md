# Neural sentiment experiment protocol

This study compares vanilla RNN and LSTM sentiment classifiers on the existing
SetFit/SST-2 CSV splits. Its questions concern classification, gradient propagation,
and dropout regularization. Results may favor either architecture or the TF-IDF
baselines.

## Data and shared model design

Use the existing 6,920 training, 872 validation, and 1,821 test examples without
re-splitting. Lowercase and split on whitespace, preserving the dataset's existing
token boundaries. Build the vocabulary from training text only, with minimum
frequency 2, a 20,000-token cap including special tokens, PAD=0, and UNK=1.
Keep at most 128 tokens. No sentence in the current three splits exceeds that
limit. Unknown words map to UNK. Record split hashes and unknown-token rates.

All models use learned 128-dimensional embeddings, one unidirectional recurrent
layer, the final valid hidden state, and a single-logit linear classifier trained
with binary cross entropy. Packed sequences exclude padding from the recurrent
computation. Dropout is applied explicitly to the final hidden state before the
classifier. It is disabled during evaluation.

## Experimental controls

The same-width comparison uses RNN-128 and LSTM-128, both without dropout.
The parameter-budget comparison uses RNN-304 and LSTM-128, both without dropout.
Their recurrent layer plus classifier contain 132,241 and 132,225 parameters,
respectively. The embedding table is identical in size across all configurations;
report embedding and non-embedding parameters separately. Matching parameter
count changes hidden-state width, so interpret both comparisons together.

The dropout ablation compares LSTM-128 with output dropout 0, 0.2, and 0.5.
Run all five configurations with seeds 42, 43, and 44, for 15 runs. Each seed
initializes identical embeddings across configurations. A separate data-loader
generator controls shuffling so architecture-specific random-number use does not
change batch order.

Use Adam with learning rate 0.001, batch size 64, at most 30 epochs, gradient
clipping at global norm 1, and early stopping with patience 5. Choose checkpoints
by validation accuracy, breaking ties using validation loss. This is a comparison
under a shared training recipe, not an exhaustive search for each architecture's
best possible performance. Any future tuning must use equal search opportunities
and validation data only.

## Measurements

Evaluate complete training and validation splits in evaluation mode after each
epoch. This makes loss curves comparable across dropout settings. Also retain the
online training loss. Record epoch time, total training time, the best epoch, and
validation/test accuracy. Report three-seed means and sample standard deviations;
these describe training randomness, not confidence intervals over test examples.

Record batch gradient norms before clipping and component gradient RMS values.
Raw global norms depend on parameter count and do not by themselves establish
vanishing gradients through time. Use a separate fixed-validation-sentence probe
to measure loss gradients with respect to earlier hidden states. Check that the
manual unroll matches the trained model's output, exclude padding, and normalize
within each sequence relative to its terminal hidden-state gradient. Report LSTM
cell-state gradients separately from hidden-state gradients.

For the time-step plot, first take the sentence median within each seed, then
display the three seed curves and their median and range. Save the contributing
sentence count at every distance. The LSTM's direct cell-state path does not all
pass through intermediate hidden states; a smaller hidden-state derivative alone
does not establish weaker overall gradient propagation or memory.

Measure inference on the same validation inputs, device, precision, CPU thread
count, and batch sizes. Warm up and repeat measurements; synchronize CUDA when
timing. Exclude file reading, tokenization, and model loading, and state whether
the remaining tensor/device transfers are included. Runtime is an observed cost,
not a fixed training constraint. Additional gradient logging and full-training
evaluation contribute to end-to-end experiment time.

## Reporting and handoff

Preserve per-run configurations, environment information, raw logs, selected
checkpoints, and predictions. Choose the final LSTM dropout by mean best validation
accuracy across the three seeds, breaking ties by mean validation loss. Publish
seed-42 predictions for that configuration and for RNN-128 as the canonical
`results/preds_lstm.csv` and `results/preds_rnn.csv`. Keep every seed's predictions
in its run directory. Do not choose a seed by test performance.

The shared prediction interface is exactly `text,label,pred`, with labels 0 for
negative and 1 for positive, in unchanged `data/test.csv` order. Reuse the negation
regex from `src/error_analysis.py`; its current test subset has 371 examples.
Report its size alongside subset accuracy. A negation keyword subset also contains
sentences where the keyword is not the main source of difficulty.

The existing Naive Bayes and Logistic Regression baselines use TF-IDF unigrams
and bigrams and therefore capture some local word order. Their results should
not be described as a comparison against exclusively unordered unigram features.
Include examples where LSTM helps, examples where baselines help, and common
failures. Do not infer a gate's causal contribution from accuracy alone.
