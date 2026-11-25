from datetime import datetime

import pytest

from yelp_case.pipeline import features

SPLITS = ("train", "validation", "test")


@pytest.fixture
def silver(spark):
    """Ten reviews, one per day, alternating restaurants and star ratings."""
    rows = []
    for day in range(1, 11):
        stars = [5, 1, 3, 4, 2][day % 5]
        categories = ["Restaurants", "Pizza"] if day % 2 else ["Restaurants", "Sushi Bars"]
        when = datetime(2020, 1, day)
        rows.append((f"r{day}", when, stars, "word " * day, "Tucson", "AZ", categories, 50, day))
    return spark.createDataFrame(
        rows,
        "review_id string, date timestamp, stars int, text string, city string, state string, "
        "categories array<string>, business_review_count int, user_review_count int",
    )


def test_add_label_drops_neutral_and_maps_stars(silver):
    rows = features.add_label(silver).collect()

    assert all(row["stars"] != 3 for row in rows)
    assert {row["stars"]: row["label"] for row in rows} == {1: 0, 2: 0, 4: 1, 5: 1}


def test_split_is_ordered_by_time(silver):
    cutoffs = features.compute_cutoffs(silver, 0.6, 0.2)
    rows = features.add_split(silver, cutoffs).collect()
    dates = {name: [r["date"] for r in rows if r["split"] == name] for name in SPLITS}

    assert max(dates["train"]) < min(dates["validation"])
    assert max(dates["validation"]) < min(dates["test"])


def test_top_categories_ignores_generic_ones(silver):
    assert features.top_categories(silver, 5) == ["Pizza", "Sushi Bars"]


def test_category_column_name():
    assert features.category_column_name("American (New)") == "cat_american_new"


def test_build_gold_has_features_and_no_leaky_columns(silver):
    gold, fitted = features.build_gold(silver, 0.6, 0.2, category_count=2)

    assert set(fitted["feature_columns"]) <= set(gold.columns)
    assert "business_stars" not in gold.columns
    assert gold.count() == 8  # two of ten reviews had 3 stars
    # The scaler was fitted on train, so train values are centred on zero.
    train_mean = gold.filter("split = 'train'").agg({"text_length_scaled": "avg"}).first()[0]
    assert abs(train_mean) < 1e-9
