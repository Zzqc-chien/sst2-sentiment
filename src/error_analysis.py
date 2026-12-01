"""Compare every model on negation vs. non-negation test sentences.

Run after all models have written results/preds_*.csv:
    python src/error_analysis.py
Outputs results/negation_summary.csv, results/negation_accuracy.png,
and prints example sentences for the slides.
Use --predictions-dir and --output-dir to analyze a separate prediction delivery.
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# SST text is tokenized ("does n't"), so match "n't" as its own pattern.
NEGATION = re.compile(
    r"\b(not|no|never|nothing|none|nobody|neither|nor|cannot|without)\b|n't",
    re.IGNORECASE,
)


def load_preds(predictions_dir=RESULTS_DIR):
    predictions_dir = Path(predictions_dir)
    files = sorted(predictions_dir.glob("preds_*.csv"))
    if not files:
        raise SystemExit(f"No {predictions_dir}/preds_*.csv found. Run the models first.")
    preds = {f.stem.removeprefix("preds_"): pd.read_csv(f, keep_default_na=False)
             for f in files}
    for name, df in preds.items():
        if not {"text", "label", "pred"}.issubset(df.columns):
            raise ValueError(f"{name} predictions must contain text, label, and pred columns")
    base = next(iter(preds.values()))
    for name, df in preds.items():  # all models must share the same test set
        if not df[["text", "label"]].equals(base[["text", "label"]]):
            raise ValueError(f"{name} uses different test text or labels, or a different row order")
    return base[["text", "label"]], {k: v.pred for k, v in preds.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=RESULTS_DIR,
                        help="Directory containing aligned preds_*.csv files (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR,
                        help="Directory for negation_summary.csv and negation_accuracy.png (default: %(default)s)")
    args = parser.parse_args()
    test, preds = load_preds(args.predictions_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    has_neg = test.text.apply(lambda t: bool(NEGATION.search(t)))
    print(f"Negation sentences: {has_neg.sum()} / {len(test)}")

    rows = []
    for name, p in preds.items():
        correct = p == test.label
        rows.append({
            "model": name,
            "all": correct.mean(),
            "negation": correct[has_neg].mean(),
            "no_negation": correct[~has_neg].mean(),
        })
    summary = pd.DataFrame(rows).set_index("model")
    summary["gap"] = summary["no_negation"] - summary["negation"]
    print(summary.round(4))
    summary.to_csv(args.output_dir / "negation_summary.csv")

    ax = summary[["no_negation", "negation"]].plot.bar(rot=0, figsize=(7, 4))
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Accuracy on sentences with vs. without negation")
    plt.tight_layout()
    plt.savefig(args.output_dir / "negation_accuracy.png", dpi=200)

    # Example sentences for the slides.
    neg = test[has_neg]
    baselines = [m for m in ("nb", "lr") if m in preds]
    if "lstm" in preds and baselines:
        lstm_ok = preds["lstm"][has_neg] == neg.label
        base_wrong = pd.concat(
            [preds[m][has_neg] != neg.label for m in baselines], axis=1).all(axis=1)
        examples = neg[lstm_ok & base_wrong]
        title = "LSTM right, all baselines wrong"
    else:
        all_wrong = pd.concat(
            [preds[m][has_neg] != neg.label for m in preds], axis=1).all(axis=1)
        examples = neg[all_wrong]
        title = "All models wrong"
    print(f"\n{title} ({len(examples)} sentences), first 8:")
    for t, y in examples.head(8).itertuples(index=False):
        print(f"  [label={y}] {t}")


if __name__ == "__main__":
    main()
