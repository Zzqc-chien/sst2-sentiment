"""Compare every model on negation vs. non-negation test sentences.

Run after all models have written results/preds_*.csv:
    python src/error_analysis.py
Outputs results/negation_summary.csv, results/negation_accuracy.png,
and prints example sentences for the slides.
"""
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


def load_preds():
    files = sorted(RESULTS_DIR.glob("preds_*.csv"))
    if not files:
        raise SystemExit("No results/preds_*.csv found. Run the models first.")
    preds = {f.stem.removeprefix("preds_"): pd.read_csv(f) for f in files}
    base = next(iter(preds.values()))
    for name, df in preds.items():  # all models must share the same test set
        assert df.text.equals(base.text), f"{name} uses a different test set"
    return base[["text", "label"]], {k: v.pred for k, v in preds.items()}


def main():
    test, preds = load_preds()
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
    summary.to_csv(RESULTS_DIR / "negation_summary.csv")

    ax = summary[["no_negation", "negation"]].plot.bar(rot=0, figsize=(7, 4))
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Accuracy on sentences with vs. without negation")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "negation_accuracy.png", dpi=200)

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
