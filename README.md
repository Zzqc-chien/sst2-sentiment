# SST-2 Sentiment: Baselines vs. LSTM

## Setup
```bash
pip install -r requirements.txt
python src/data.py          # saves data/train.csv, validation.csv, test.csv
```
Everyone loads these CSVs (`from data import load_splits`). Do not re-split.

## Prediction format
Each model saves test predictions to `results/preds_<model>.csv`
with columns `text, label, pred`, in the same row order as `data/test.csv`.
Examples: `preds_nb.csv`, `preds_lr.csv`, `preds_lstm.csv`, `preds_rnn.csv`.

## Run
```bash
python src/baselines.py       # Naive Bayes + Logistic Regression
python src/error_analysis.py  # negation analysis over all preds_*.csv
```
