"""Evaluate the saved models: ``python -m yelp_case.model.evaluate``.

Scores every model on the validation and test samples, then writes

* ``reports/metrics.json``   the numbers,
* ``reports/errors.csv``     the test reviews the text model got most wrong,
* ``reports/model_card.md``  a one-page summary a reader can trust.

The test split is the newest 10 % of reviews. It is only used here, never
for training or for choosing settings.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from yelp_case.model.data import load_split
from yelp_case.spark import get_spark, load_config

NEGATIVE, POSITIVE = 0, 1
ERRORS_TO_KEEP = 30


def model_inputs(name: str, data: pd.DataFrame, feature_columns: list[str]):
    """Pick the input a model expects: review text, or the feature columns."""
    return data["text"] if name == "text" else data[feature_columns]


def score(labels: pd.Series, predicted: np.ndarray, probability: np.ndarray) -> dict:
    """Compute the metrics we report.

    Positive reviews are the majority, so plain accuracy flatters every
    model. Recall and precision on the *negative* class show whether the
    model finds the unhappy customers, which is the useful part.
    """
    return {
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "negative_precision": precision_score(
            labels, predicted, pos_label=NEGATIVE, zero_division=0
        ),
        "negative_recall": recall_score(labels, predicted, pos_label=NEGATIVE),
        "negative_f1": f1_score(labels, predicted, pos_label=NEGATIVE),
        "roc_auc": roc_auc_score(labels, probability),
    }


def evaluate_models(bundle: dict, splits: dict[str, pd.DataFrame]) -> dict:
    """Score every model on every split."""
    results = {}
    for split_name, data in splits.items():
        for model_name, model in bundle["models"].items():
            inputs = model_inputs(model_name, data, bundle["feature_columns"])
            probability = model.predict_proba(inputs)[:, POSITIVE]
            metrics = score(data["label"], model.predict(inputs), probability)
            results[f"{split_name}/{model_name}"] = metrics
    return results


def worst_errors(bundle: dict, test: pd.DataFrame) -> pd.DataFrame:
    """Return the test reviews where the text model was most confidently wrong.

    Reading these is the fastest way to learn what the model cannot do.
    """
    probability = bundle["models"]["text"].predict_proba(test["text"])[:, POSITIVE]
    predicted = (probability >= 0.5).astype(int)
    scored = test.assign(probability_positive=probability, predicted=predicted)
    wrong = scored[scored["predicted"] != scored["label"]].copy()
    wrong["confidence"] = (wrong["probability_positive"] - 0.5).abs()
    columns = ["review_id", "stars", "label", "predicted", "probability_positive", "text"]
    return wrong.sort_values("confidence", ascending=False).head(ERRORS_TO_KEEP)[columns]


def model_card(bundle: dict, results: dict, matrix: np.ndarray, test: pd.DataFrame) -> str:
    """Write the one-page summary in Markdown."""
    columns = ["split", "model", "accuracy", "balanced acc.", "neg. precision", "neg. recall"]
    columns += ["neg. F1", "ROC AUC"]
    lines = ["| " + " | ".join(columns) + " |", "|---" * len(columns) + "|"]
    for key, m in results.items():
        split_name, model_name = key.split("/")
        lines.append(
            f"| {split_name} | {model_name} | {m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} "
            f"| {m['negative_precision']:.3f} | {m['negative_recall']:.3f} "
            f"| {m['negative_f1']:.3f} | {m['roc_auc']:.3f} |"
        )
    (tn, fp), (fn, tp) = matrix
    return f"""# Model card: restaurant review sentiment

**Question.** Is a restaurant review positive (4-5 stars) or negative (1-2 stars), judged from
its text? Three-star reviews are out of scope.

**Model.** TF-IDF (words and word pairs, {bundle["settings"]["max_features"]:,} features) +
logistic regression. Trained {bundle["trained_at"]} on {bundle["train_rows"]:,} reviews written
between {bundle["train_period"][0][:10]} and {bundle["train_period"][1][:10]}.

**Test data.** {len(test):,} reviews sampled from the newest 10 % of the data
({str(test["date"].min())[:10]} to {str(test["date"].max())[:10]}); never used in training.

## Results

{chr(10).join(lines)}

`majority` always answers "positive". `metadata` uses cuisine flags, text length and review
counts but not the text. `text` is the model.

## Confusion matrix of the text model on the test sample

| | predicted negative | predicted positive |
|---|---|---|
| **really negative** | {tn:,} | {fp:,} |
| **really positive** | {fn:,} | {tp:,} |

## Limits

- English restaurant reviews from a few North American metro areas only.
- Words are counted, not understood: sarcasm, and praise for the food next to a complaint about
  the service, are the typical errors. `make evaluate` writes the 30 worst to
  `reports/errors.csv`, which is not committed because it holds Yelp review texts.
- Stars are the label, and people use stars differently; some "errors" are odd labels.
- Language drifts. The gap between validation and test scores shows how fast; retraining and
  re-scoring on recent reviews should be scheduled.
"""


def main() -> None:
    """Load the models and the evaluation samples, score, and write the outputs."""
    config = load_config()
    settings, paths = config["model"], config["paths"]
    bundle = joblib.load(settings["path"])

    spark = get_spark("yelp-evaluate", config)
    spark.sparkContext.setLogLevel("ERROR")
    splits = {
        name: load_split(spark, paths["gold"], name, settings["eval_rows"], settings["seed"])
        for name in ("validation", "test")
    }
    spark.stop()

    results = evaluate_models(bundle, splits)
    test = splits["test"]
    matrix = confusion_matrix(test["label"], bundle["models"]["text"].predict(test["text"]))

    reports = Path(paths["reports"])
    (reports / "metrics.json").write_text(json.dumps(results, indent=2))
    worst_errors(bundle, test).to_csv(reports / "errors.csv", index=False)
    (reports / "model_card.md").write_text(model_card(bundle, results, matrix, test))
    for key, metrics in results.items():
        print(f"{key:22s} " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
