"""TF-IDF + Naive Bayes / Logistic Regression baselines.

Run:  python src/baselines.py
Saves test-set predictions to results/preds_nb.csv and results/preds_lr.csv
(columns: text, label, pred).
"""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB

from data import load_splits

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_preds(name, test, preds):
    RESULTS_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame({"text": test.text, "label": test.label, "pred": preds})
    out.to_csv(RESULTS_DIR / f"preds_{name}.csv", index=False)


def tune(make_model, values, X_tr, y_tr, X_val, y_val):
    """Pick the hyperparameter value with the best validation accuracy."""
    best = None
    for v in values:
        model = make_model(v).fit(X_tr, y_tr)
        acc = accuracy_score(y_val, model.predict(X_val))
        print(f"  {v}: val acc = {acc:.4f}")
        if best is None or acc > best[1]:
            best = (v, acc, model)
    return best


def main():
    train, val, test = load_splits()

    # Unigrams + bigrams so phrases like "not good" become features.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_tr = vec.fit_transform(train.text)  # fit on train only
    X_val, X_te = vec.transform(val.text), vec.transform(test.text)

    print("Naive Bayes (alpha):")
    alpha, _, nb = tune(lambda a: MultinomialNB(alpha=a),
                        [0.1, 0.5, 1.0], X_tr, train.label, X_val, val.label)

    print("Logistic Regression (C):")
    C, _, lr = tune(lambda c: LogisticRegression(C=c, max_iter=1000),
                    [0.1, 1.0, 10.0], X_tr, train.label, X_val, val.label)

    for name, model, hp in [("nb", nb, f"alpha={alpha}"), ("lr", lr, f"C={C}")]:
        preds = model.predict(X_te)
        print(f"{name.upper()} ({hp}) test acc = {accuracy_score(test.label, preds):.4f}")
        save_preds(name, test, preds)


if __name__ == "__main__":
    main()
