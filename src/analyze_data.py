"""Describe the actual SST-2 CSVs and export EDA tables and scientific figures.

Run: python src/analyze_data.py
Only reads the existing splits; never changes data, predictions, or model choices.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "validation", "test")
NEGATION = re.compile(
    r"\b(not|no|never|nothing|none|nobody|neither|nor|cannot|without)\b|n't",
    re.IGNORECASE,
)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def length_stats(values):
    values = np.asarray(values)
    return {
        "min": int(values.min()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        **{name: float(np.percentile(values, q)) for name, q in
           (("p25", 25), ("median", 50), ("p75", 75), ("p90", 90),
            ("p95", 95), ("p99", 99))},
        "max": int(values.max()),
    }


def duplicate_audit(records, normalized=False):
    groups = defaultdict(list)
    for record in records:
        key = " ".join(record["text"].lower().split()) if normalized else record["text"]
        groups[key].append(record)
    within = {}
    for split in SPLITS:
        counts = Counter(key for key, members in groups.items()
                         for row in members if row["split"] == split)
        within[split] = {
            "duplicated_text_groups": sum(n > 1 for n in counts.values()),
            "extra_duplicate_rows": sum(n - 1 for n in counts.values()),
        }
    overlaps = []
    for left, right in itertools.combinations(SPLITS, 2):
        matches = [(key, members) for key, members in groups.items()
                   if {left, right}.issubset({row["split"] for row in members})]
        overlaps.append({
            "left": left, "right": right, "shared_texts": len(matches),
            "left_rows": sum(row["split"] == left for _, members in matches for row in members),
            "right_rows": sum(row["split"] == right for _, members in matches for row in members),
        })
    conflicts = [key for key, members in groups.items() if len({r["label"] for r in members}) > 1]
    details = [{"text_key": key, "split": row["split"], "row_id": row["row_id"],
                "label": row["label"], "group_rows": len(members)}
               for key, members in groups.items() if len(members) > 1 for row in members]
    return {"within_split": within, "cross_split": overlaps,
            "conflicting_label_texts": conflicts}, details


def summarize(records, vocabulary):
    labels = Counter(row["label"] for row in records)
    tokens = Counter(token for row in records for token in row["text"].lower().split())
    unknown = sum(count for token, count in tokens.items() if token not in vocabulary)
    return {
        "rows": len(records), "negative": labels[0], "positive": labels[1],
        "positive_rate": labels[1] / len(records),
        "words": length_stats([row["words"] for row in records]),
        "characters": length_stats([row["characters"] for row in records]),
        "by_label": {
            str(label): {"rows": labels[label],
                         "words": length_stats([r["words"] for r in records if r["label"] == label]),
                         "characters": length_stats([r["characters"] for r in records if r["label"] == label])}
            for label in (0, 1)
        },
        "tokens": sum(tokens.values()), "unique_tokens": len(tokens),
        "unknown_tokens": unknown,
        "unknown_token_rate": unknown / sum(tokens.values()),
        "rows_with_unknown_tokens": sum(row["unknown_tokens"] > 0 for row in records),
        "negation_rows": sum(row["has_negation"] for row in records),
        "negation_positive": sum(row["has_negation"] and row["label"] == 1 for row in records),
        "longer_than_64": sum(row["words"] > 64 for row in records),
        "longer_than_128": sum(row["words"] > 128 for row in records),
    }


def make_figures(groups, summary, vocabulary_size, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "medium", "pdf.fonttype": 42})
    split_colors = ("#2876B8", "#D18B27", "#2E937A")
    label_colors = ("#CB6A56", "#428D83")
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), layout="constrained")
    fig.suptitle("SST-2 | Dataset profile", fontsize=21, fontweight="medium")
    x = np.arange(3)
    negatives = np.array([summary[split]["negative"] for split in SPLITS])
    positives = np.array([summary[split]["positive"] for split in SPLITS])
    ax = axes[0, 0]
    ax.bar(x, negatives, color=label_colors[0], label="Negative (0)", width=.6)
    ax.bar(x, positives, bottom=negatives, color=label_colors[1], label="Positive (1)", width=.6)
    for i, split in enumerate(SPLITS):
        total = summary[split]["rows"]
        ax.text(i, negatives[i] / 2, f"{negatives[i]:,}", ha="center", va="center", color="white")
        ax.text(i, negatives[i] + positives[i] / 2, f"{positives[i]:,}", ha="center", va="center", color="white")
        ax.text(i, total + 120, f"n={total:,}\n{positives[i]/total:.1%} positive", ha="center", va="bottom", fontsize=9)
    ax.set(xticks=x, xticklabels=["Train", "Validation", "Test"], ylabel="Sentences",
           ylim=(0, 8600), title="A  |  Labels and split sizes")
    ax.legend(frameon=False, loc="upper right")

    for ax, metric, edges, xlabel, title in (
        (axes[0, 1], "words", np.arange(.5, 61, 5), "Whitespace tokens per sentence", "B  |  Token-length distribution"),
        (axes[0, 2], "characters", np.arange(0, 301, 25), "Characters per sentence (including spaces)", "C  |  Character-length distribution"),
    ):
        for split, color in zip(SPLITS, split_colors):
            values = [row[metric] for row in groups[split]]
            ax.hist(values, bins=edges, weights=np.full(len(values), 100 / len(values)),
                    histtype="step", linewidth=2, color=color,
                    label=f"{split.title()} (n={len(values):,})")
        ax.set(xlabel=xlabel, ylabel="Sentences per bin (%)", title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=.15)

    ax = axes[1, 0]
    for i, split in enumerate(SPLITS):
        for label in (0, 1):
            position = i + (label - .5) * .34
            values = [row["words"] for row in groups[split] if row["label"] == label]
            box = ax.boxplot([values], positions=[position], widths=.27, patch_artist=True,
                             showfliers=False, manage_ticks=False,
                             medianprops={"color": "#202B35", "linewidth": 1.5},
                             whiskerprops={"color": "#77818A"}, capprops={"color": "#77818A"})
            box["boxes"][0].set(facecolor=label_colors[label], edgecolor="none", alpha=.75)
    ax.set(xticks=x, xticklabels=["Train", "Validation", "Test"], ylabel="Whitespace tokens",
           title="D  |  Length by sentiment")
    ax.text(.02, .98, "Left: negative · Right: positive\nBox: IQR; whiskers: 1.5×IQR; outliers hidden",
            transform=ax.transAxes, va="top", fontsize=8.5)
    ax.set_ylim(0, 62)
    ax.grid(axis="y", alpha=.15)

    ax = axes[1, 1]
    unknown_rates = [100 * summary[split]["unknown_token_rate"] for split in SPLITS]
    bars = ax.bar(x, unknown_rates, color=split_colors, width=.6)
    for bar, split in zip(bars, SPLITS):
        values = summary[split]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .2,
                f"{values['unknown_token_rate']:.2%}\n{values['unknown_tokens']:,} / {values['tokens']:,}",
                ha="center", fontsize=9)
    ax.set(xticks=x, xticklabels=["Train", "Validation", "Test"], ylabel="Unknown token occurrences (%)",
           ylim=(0, max(unknown_rates) * 1.35), title="E  |  Coverage of the neural vocabulary")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.text(.02, .98, "Train-only vocabulary · min frequency 2\n"
            f"{vocabulary_size:,} lexical tokens + PAD / UNK",
            transform=ax.transAxes, va="top", fontsize=8.5)
    ax.grid(axis="y", alpha=.15)

    ax = axes[1, 2]
    all_rows = groups["all"]
    p95 = summary["all"]["words"]["p95"]
    ax.hlines(95, p95, summary["all"]["words"]["max"], color="#8B9399", linewidth=1, linestyle="--")
    ax.vlines(p95, 0, 95, color="#8B9399", linewidth=1, linestyle="--")
    ax.text(p95 + 1, 45, f"P95 = {p95:g} tokens", color="#48535C")
    ax.text(.03, .95, f"Median: {summary['all']['words']['median']:g} tokens\n"
            f"Maximum: {summary['all']['words']['max']} tokens\n"
            "No truncation at 128", transform=ax.transAxes, va="top")
    ax.set(xlabel="Whitespace tokens per sentence", ylabel="Cumulative share of sentences (%)",
           ylim=(0, 105), title="F  |  How much text fits the length limit?")
    sorted_lengths = np.sort([row["words"] for row in all_rows])
    ax.step(sorted_lengths, np.arange(1, len(sorted_lengths) + 1) / len(sorted_lengths) * 100,
            where="post", color=split_colors[0], linewidth=2)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y", alpha=.15)

    fig.savefig(output / "dataset_overview.png", dpi=180)
    fig.savefig(output / "dataset_overview.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "data_analysis")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    records = []
    source_hashes = {}
    for split in SPLITS:
        path = args.data_dir / f"{split}.csv"
        source_hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline="", encoding="utf-8") as handle:
            for row_id, row in enumerate(csv.DictReader(handle)):
                if row.get("text") is None or not row["text"].strip() or row.get("label") not in {"0", "1"}:
                    raise ValueError(f"Missing/empty text or invalid label at {split} row {row_id}")
                text = row["text"]
                records.append({"split": split, "row_id": row_id, "text": text,
                                "label": int(row["label"]), "words": len(text.lower().split()),
                                "characters": len(text), "has_negation": bool(NEGATION.search(text))})
    groups = {split: [row for row in records if row["split"] == split] for split in SPLITS}
    groups["all"] = records
    train_counts = Counter(token for row in groups["train"] for token in row["text"].lower().split())
    vocabulary = set(sorted((token for token, count in train_counts.items() if count >= 2),
                            key=lambda token: (-train_counts[token], token))[:19998])
    for row in records:
        row["unknown_tokens"] = sum(token not in vocabulary for token in row["text"].lower().split())
    summary = {split: summarize(rows, vocabulary) for split, rows in groups.items()}
    exact, _ = duplicate_audit(records)
    normalized, duplicate_rows = duplicate_audit(records, normalized=True)
    result = {
        "source": {"dataset": "SetFit/sst2", "csv_sha256": source_hashes},
        "definitions": {
            "word_length": "len(text.lower().split()); whitespace-delimited tokens, including separated punctuation",
            "character_length": "len(text); Unicode code points, including spaces and punctuation",
            "percentiles": "numpy.percentile, linear interpolation; fractional percentiles are not literal sentence lengths",
            "labels": {"0": "negative", "1": "positive"},
            "unknown_rate": "Unknown lexical token occurrences / all lexical token occurrences; train-only vocab, min_freq=2, max_vocab=20000 including PAD/UNK",
            "negation": "Lexical regex presence only, not a semantic negation annotation",
            "normalized_duplicate": "lowercase and collapse whitespace; punctuation preserved",
            "row_id": "zero-based row number within source CSV, excluding header",
        },
        "splits": summary,
        "quality": {"empty_or_missing_text": 0, "invalid_or_missing_label": 0,
                    "exact_duplicates": exact, "normalized_duplicates": normalized},
        "vocabulary": {"train_unique_types": len(train_counts), "retained_lexical_types": len(vocabulary),
                       "with_special_tokens": len(vocabulary) + 2,
                       "singleton_types": sum(count == 1 for count in train_counts.values())},
        "length_examples": {
            split: {"shortest": sorted(rows, key=lambda row: (row["words"], row["row_id"]))[:3],
                    "longest": sorted(rows, key=lambda row: (-row["words"], row["row_id"]))[:3]}
            for split, rows in groups.items() if split != "all"
        },
    }
    (output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = []
    for split, values in summary.items():
        table.append({"split": split, **{key: values[key] for key in
                      ("rows", "negative", "positive", "positive_rate", "tokens", "unique_tokens",
                       "unknown_tokens", "unknown_token_rate", "negation_rows", "longer_than_128")},
                      **{f"{metric}_{key}": val for metric in ("words", "characters")
                         for key, val in values[metric].items()}})
    write_csv(output / "split_summary.csv", table)
    write_csv(output / "example_statistics.csv", ({key: val for key, val in row.items() if key != "text"} for row in records))
    write_csv(output / "duplicate_rows.csv", duplicate_rows)
    write_csv(output / "label_length_summary.csv", (
        {"split": split, "label": label, "rows": values["rows"],
         **{f"{metric}_{key}": val for metric in ("words", "characters") for key, val in values[metric].items()}}
        for split in groups for label, values in summary[split]["by_label"].items()))
    write_csv(output / "train_token_frequencies.csv", (
        {"token": token, "count": count, "retained_in_neural_vocab": token in vocabulary}
        for token, count in sorted(train_counts.items(), key=lambda pair: (-pair[1], pair[0]))))
    assert sum(summary[split]["rows"] for split in SPLITS) == summary["all"]["rows"]
    for values in summary.values():
        assert values["negative"] + values["positive"] == values["rows"]
        assert values["unknown_tokens"] <= values["tokens"]
    if not args.no_plots:
        make_figures(groups, summary, len(vocabulary), output)
    print(json.dumps({"output": str(output.resolve()), "splits": {
        split: {key: values[key] for key in ("rows", "negative", "positive", "positive_rate", "words", "characters", "unknown_token_rate")}
        for split, values in summary.items()}, "quality": result["quality"], "vocabulary": result["vocabulary"]}, indent=2))


if __name__ == "__main__":
    main()
