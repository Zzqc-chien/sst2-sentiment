"""Compare models on linguistically difficult test subgroups.

Subgroups: negation words, contrast ("but"), and sentences containing words
never seen in training. Also exports example sentences for the slides.

Run:
    python src/subgroup_analysis.py
    python src/subgroup_analysis.py --extra lstm_random=results/b_fixed15/canonical_preds/preds_lstm_size_none.csv

Outputs (in --output-dir, default results/current_delivery/subgroup_analysis):
    subgroup_summary.csv    accuracy (%) per model x subgroup, with sentence counts
    subgroup_accuracy.png   grouped bar chart for the slides
    examples.csv            sentences where LSTM and NB/LR disagree
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from error_analysis import NEGATION, load_preds

ROOT = Path(__file__).resolve().parent.parent
PREDS_DIR = ROOT / "results" / "current_delivery" / "canonical_preds"
OUT_DIR = ROOT / "results" / "current_delivery" / "subgroup_analysis"

MODEL_ORDER = ["nb", "lr", "rnn", "lstm_random", "lstm"]
MODEL_LABELS = {"nb": "TF-IDF + NB", "lr": "TF-IDF + LR", "rnn": "RNN",
                "lstm_random": "LSTM (random emb.)", "lstm": "LSTM (GloVe)"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def subgroups(test, train_text):
    vocab = {w for s in train_text for w in s.lower().split()}
    tokens = test.text.str.lower().str.split()
    return {
        "All": pd.Series(True, index=test.index),
        "Negation": test.text.apply(lambda t: bool(NEGATION.search(t))),
        'Contrast ("but")': tokens.apply(lambda ws: "but" in ws),
        "Unseen words": tokens.apply(lambda ws: any(w not in vocab for w in ws)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=PREDS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--extra", action="append", default=[],
                        help="Extra model as name=path/to/preds.csv (repeatable)")
    args = parser.parse_args()

    test, preds = load_preds(args.predictions_dir)
    for item in args.extra:
        name, path = item.split("=", 1)
        df = pd.read_csv(path, keep_default_na=False)
        if not df[["text", "label"]].equals(test[["text", "label"]]):
            raise ValueError(f"{name} uses a different test set or row order")
        preds[name] = df.pred

    train = pd.read_csv(ROOT / "data" / "train.csv", keep_default_na=False)
    groups = subgroups(test, train.text)
    models = [m for m in MODEL_ORDER if m in preds] + \
             [m for m in preds if m not in MODEL_ORDER]

    rows = []
    for g, mask in groups.items():
        row = {"subgroup": g, "n": int(mask.sum())}
        for m in models:
            row[m] = round(100 * (preds[m] == test.label)[mask].mean(), 1)
        rows.append(row)
    summary = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "subgroup_summary.csv", index=False)
    print(summary.to_string(index=False))

    # Grouped bar chart: one cluster per subgroup, one bar per model.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(summary))]
        bars = ax.bar(xs, summary[m], width * 0.92, color=COLORS[i % len(COLORS)],
                      label=MODEL_LABELS.get(m, m))
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2, color="#444444")
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(summary.subgroup, summary.n)])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(60, 92)
    ax.set_title("Test accuracy by sentence type", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=len(models), loc="upper center",
              bbox_to_anchor=(0.5, -0.15), fontsize=8)
    plt.tight_layout()
    plt.savefig(args.output_dir / "subgroup_accuracy.png", dpi=200)

    # Example sentences where the LSTM and the bag-of-words baselines disagree.
    if "lstm" in preds and {"nb", "lr"} <= preds.keys():
        ok = {m: preds[m] == test.label for m in ("lstm", "nb", "lr")}
        cases = {
            "lstm_right_baselines_wrong": ok["lstm"] & ~ok["nb"] & ~ok["lr"],
            "baselines_right_lstm_wrong": ~ok["lstm"] & ok["nb"] & ok["lr"],
        }
        ex = []
        for case, mask in cases.items():
            for g, gmask in list(groups.items())[1:]:
                sel = test[mask & gmask]
                ex.append(sel.assign(case=case, subgroup=g))
        examples = pd.concat(ex)[["case", "subgroup", "label", "text"]]
        examples.to_csv(args.output_dir / "examples.csv", index=False)
        print()
        for case, mask in cases.items():
            print(f"{case}: {int(mask.sum())} sentences")


if __name__ == "__main__":
    main()
