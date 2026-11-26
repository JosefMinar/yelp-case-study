import pandas as pd

from yelp_case.model import evaluate, train


def make_reviews(copies: int) -> pd.DataFrame:
    good = ["great food and friendly staff", "delicious, we loved it", "amazing tacos, great"]
    bad = ["terrible food and rude staff", "awful, we hated it", "cold tacos, terrible service"]
    texts = (good + bad) * copies
    labels = ([1] * 3 + [0] * 3) * copies
    return pd.DataFrame({"text": texts, "label": labels, "length_scaled": [0.1, 0.2] * 3 * copies})


def test_text_model_learns_obvious_sentiment():
    data = make_reviews(copies=5)
    models = train.train_models(data, ["length_scaled"], max_features=1000, seed=0)

    predicted = models["text"].predict(pd.Series(["great service", "rude and terrible"]))

    assert list(predicted) == [1, 0]
    assert set(models) == {"majority", "metadata", "text"}


def test_score_reports_negative_class_metrics():
    labels = pd.Series([0, 0, 1, 1])
    predicted = pd.Series([0, 1, 1, 1]).to_numpy()

    metrics = evaluate.score(labels, predicted, probability=predicted)

    assert metrics["accuracy"] == 0.75
    assert metrics["negative_recall"] == 0.5  # found one of two negative reviews
    assert metrics["negative_precision"] == 1.0
