"""Trains and evaluates the model:  python -m ml.train

1. Train every candidate on the old releases.
2. Compare them on the validation releases. Pick the winner and its threshold.
3. Retrain the winner on old + validation releases.
4. Evaluate ONCE on the newest releases, which played no part in any choice.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ml.data import load_dataset, split_by_release
from ml.features import FEATURES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# "If we can only review 20% of the files, how many defects do we find?"
REVIEW_SHARE = 0.20


def make_candidates():
    # class_weight="balanced": only about 4% of files are defective. Without it,
    # a model can be 96% accurate by calling every file clean.
    logistic = make_pipeline(
        FunctionTransformer(np.log1p),   # sizes are very skewed: most small, a few huge
        StandardScaler(),                # puts all features on the same scale
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    forest = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42,
    )
    size_only = make_pipeline(
        FunctionTransformer(np.log1p), StandardScaler(),
        LogisticRegression(class_weight="balanced"),
    )
    return {
        # The baseline. "Big files have more bugs" is free advice, so a model is
        # only worth having if it beats this.
        "File size only": (size_only, ["code_lines"]),
        "Logistic regression": (logistic, FEATURES),
        "Random forest": (forest, FEATURES),
    }


def best_threshold(actual, scores):
    """The score above which F1 is highest."""
    precision, recall, thresholds = precision_recall_curve(actual, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[np.argmax(f1[:-1])])


def defects_found_in_top(data, scores, share=REVIEW_SHARE):
    """Share of defective files found by reviewing the riskiest `share` of each release."""
    data = data.assign(score=scores)
    found = sum(
        release.nlargest(round(share * len(release)), "score")["defective"].sum()
        for _, release in data.groupby(["project", "release"])
    )
    return found / data["defective"].sum()


def evaluate(data, scores, threshold):
    actual, predicted = data["defective"], scores >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    result = {
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "pr_auc": average_precision_score(actual, scores),
        "roc_auc": roc_auc_score(actual, scores),
        "found_in_top_20": defects_found_in_top(data, scores),
    }
    result = {name: round(float(value), 4) for name, value in result.items()}
    result |= {"true_positives": int(tp), "false_positives": int(fp),
               "false_negatives": int(fn), "true_negatives": int(tn),
               "components": len(data), "defective": int(actual.sum())}
    return result


def fit_and_score(model, features, train, other):
    model.fit(train[features], train["defective"])
    return model.predict_proba(other[features])[:, 1]


def random_split_score(data, model, features):
    """What we would have reported with the wrong, random split. Shown for comparison."""
    train, test = train_test_split(
        data, test_size=0.25, random_state=42, stratify=data["defective"]
    )
    train, validation = train_test_split(
        train, test_size=0.25, random_state=42, stratify=train["defective"]
    )
    threshold = best_threshold(
        validation["defective"], fit_and_score(model, features, train, validation)
    )
    return evaluate(test, model.predict_proba(test[features])[:, 1], threshold)


def main():
    data = load_dataset()
    train, validation, test = split_by_release(data)
    past = pd.concat([train, validation])

    candidates, report = make_candidates(), []
    for name, (model, features) in candidates.items():
        scores = fit_and_score(model, features, train, validation)
        threshold = best_threshold(validation["defective"], scores)
        report.append({
            "name": name, "threshold": threshold,
            # Scores above this level are the riskiest 20% of the validation files
            "medium_threshold": float(np.quantile(scores, 1 - REVIEW_SHARE)),
            "validation": evaluate(validation, scores, threshold),
        })

    # The tool makes a review shortlist, so the best shortlist wins.
    # Test results are not looked at here.
    winner = max(report, key=lambda row: row["validation"]["found_in_top_20"])

    for row in report:
        model, features = candidates[row["name"]]
        scores = fit_and_score(model, features, past, test)
        row["test"] = evaluate(test, scores, row["threshold"])
        if row is winner:
            test_scores = scores

    model, features = candidates[winner["name"]]
    per_project = []
    for project, rows in test.assign(score=test_scores).groupby("project"):
        per_project.append({
            "project": project, "release": rows["release"].iloc[0],
            **evaluate(rows, rows["score"], winner["threshold"]),
        })

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({
        "model": model, "features": features, "name": winner["name"],
        "high": winner["threshold"],
        "medium": min(winner["medium_threshold"], winner["threshold"]),
    }, MODEL_PATH)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "winner": winner["name"], "candidates": report, "per_project": per_project,
        "splits": {name: {"components": len(part), "defective": int(part["defective"].sum())}
                   for name, part in (("train", train), ("validation", validation), ("test", test))},
        "random_split": random_split_score(data, make_candidates()[winner["name"]][0], features),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    for row in report:
        print(f"\n{row['name']}{'  <- chosen on validation' if row is winner else ''}")
        for part in ("validation", "test"):
            m = row[part]
            print(f"  {part:<11} precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  PR AUC {m['pr_auc']:.3f}  top 20% finds {m['found_in_top_20']:.1%}")
    print(f"\nWith a random split F1 would have looked like {metrics['random_split']['f1']:.3f}")


if __name__ == "__main__":
    main()
