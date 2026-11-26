"""Train the sentiment models: ``python -m yelp_case.model.train``.

Three models, from dumb to useful, so the result has something to beat:

* ``majority``  always predicts the most common class.
* ``metadata``  logistic regression on the non-text features only.
* ``text``      TF-IDF of the review text + logistic regression.

All three are saved in one file together with the settings that produced
them, so an evaluation can always be traced back to its training run.
"""

from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from yelp_case.model.data import load_fitted, load_split
from yelp_case.spark import get_spark, load_config


def build_text_model(max_features: int, seed: int) -> Pipeline:
    """TF-IDF on words and word pairs, then logistic regression.

    Word pairs matter for sentiment: "not good" must not look like "good".
    ``class_weight="balanced"`` makes mistakes on the rarer negative class
    count as much as mistakes on the positive class.
    """
    return make_pipeline(
        TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=5, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
    )


def train_models(train, feature_columns: list[str], max_features: int, seed: int) -> dict:
    """Fit the three models on the training sample."""
    labels = train["label"]
    majority = DummyClassifier(strategy="most_frequent").fit(train[feature_columns], labels)
    metadata = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed).fit(
        train[feature_columns], labels
    )
    text = build_text_model(max_features, seed).fit(train["text"], labels)
    return {"majority": majority, "metadata": metadata, "text": text}


def main() -> None:
    """Sample the training split, fit the models and save them."""
    config = load_config()
    settings, gold_dir = config["model"], config["paths"]["gold"]
    spark = get_spark("yelp-train", config)
    spark.sparkContext.setLogLevel("ERROR")
    train = load_split(spark, gold_dir, "train", settings["train_rows"], settings["seed"])
    spark.stop()

    feature_columns = load_fitted(gold_dir)["feature_columns"]
    models = train_models(train, feature_columns, settings["max_features"], settings["seed"])

    bundle = {
        "models": models,
        "feature_columns": feature_columns,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "train_rows": len(train),
        "train_period": [str(train["date"].min()), str(train["date"].max())],
        "settings": settings,
    }
    target = Path(settings["path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)
    print(f"trained on {len(train):,} reviews, saved to {target}")


if __name__ == "__main__":
    main()
