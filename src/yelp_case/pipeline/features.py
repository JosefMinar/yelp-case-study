"""Gold stage: the table a machine-learning algorithm can use directly.

Three rules guard against fooling ourselves:

1. Split by time, not at random. The model is trained on older reviews and
   tested on the newest, which is how it would be used in production.
2. Anything "learned" from data (top categories, means, standard deviations)
   is learned from the training rows only and then applied to all rows.
3. Columns that already contain the answer are left out. A restaurant's
   average stars and a user's average stars both include the very review
   we are trying to predict (target leakage), so they stay in silver.
"""

import re
from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from yelp_case.pipeline.clean import RESTAURANT_CATEGORY

NEUTRAL_STARS = 3
NUMERIC_COLUMNS = ("text_length", "business_review_count", "user_review_count")
# Categories every restaurant has; they carry no information.
GENERIC_CATEGORIES = (RESTAURANT_CATEGORY, "Food")


@dataclass(frozen=True)
class SplitCutoffs:
    """Timestamps (seconds since 1970) separating train, validation and test."""

    validation_start: float
    test_start: float


def add_label(reviews: DataFrame) -> DataFrame:
    """Drop 3-star reviews and label the rest: 1 = positive (4-5), 0 = negative (1-2).

    Three stars is genuinely mixed opinion. Forcing it into either class
    would teach the model noise, so the question is narrowed instead.
    """
    return reviews.filter(F.col("stars") != NEUTRAL_STARS).withColumn(
        "label", (F.col("stars") >= 4).cast("int")
    )


def compute_cutoffs(reviews: DataFrame, train_share: float, validation_share: float):
    """Find the two dates that cut the data into train / validation / test by time."""
    quantiles = [train_share, train_share + validation_share]
    validation_start, test_start = reviews.select(
        F.unix_timestamp("date").alias("ts")
    ).approxQuantile("ts", quantiles, 0.001)
    return SplitCutoffs(validation_start, test_start)


def add_split(reviews: DataFrame, cutoffs: SplitCutoffs) -> DataFrame:
    """Add a ``split`` column: oldest reviews train, newest test."""
    timestamp = F.unix_timestamp("date")
    return reviews.withColumn(
        "split",
        F.when(timestamp < cutoffs.validation_start, "train")
        .when(timestamp < cutoffs.test_start, "validation")
        .otherwise("test"),
    )


def top_categories(train: DataFrame, how_many: int) -> list[str]:
    """Return the most common cuisine categories in the training rows."""
    rows = (
        train.select(F.explode("categories").alias("category"))
        .filter(~F.col("category").isin(*GENERIC_CATEGORIES) & (F.col("category") != ""))
        .groupBy("category")
        .count()
        .orderBy(F.desc("count"), "category")
        .limit(how_many)
        .collect()
    )
    return [row["category"] for row in rows]


def category_column_name(category: str) -> str:
    """Turn "American (New)" into the column name ``cat_american_new``."""
    return "cat_" + re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_")


def add_category_flags(reviews: DataFrame, categories: list[str]) -> DataFrame:
    """Encode the categorical ``categories`` array as one 0/1 column per category.

    A restaurant can be both "Pizza" and "Italian", so this is multi-hot
    rather than one-hot encoding.
    """
    flags = {
        category_column_name(category): F.array_contains("categories", category).cast("int")
        for category in categories
    }
    return reviews.withColumns(flags)


def add_numeric_features(reviews: DataFrame) -> DataFrame:
    """Add text length, fill missing counts with 0 and compress long tails.

    Review counts are heavily skewed (a few users wrote thousands of reviews).
    ``log1p`` pulls the tail in so one extreme value cannot dominate.
    """
    filled = reviews.withColumn("text_length", F.length("text")).fillna(
        0, subset=["business_review_count", "user_review_count"]
    )
    return filled.withColumns({f"{name}_log": F.log1p(F.col(name)) for name in NUMERIC_COLUMNS})


def fit_scaler(train: DataFrame) -> dict[str, tuple[float, float]]:
    """Compute mean and standard deviation of each numeric feature on train only."""
    aggregates = []
    for name in NUMERIC_COLUMNS:
        aggregates += [F.mean(f"{name}_log").alias(f"{name}_mean")]
        aggregates += [F.stddev(f"{name}_log").alias(f"{name}_std")]
    row = train.agg(*aggregates).first()
    return {name: (row[f"{name}_mean"], row[f"{name}_std"] or 1.0) for name in NUMERIC_COLUMNS}


def apply_scaler(reviews: DataFrame, scaler: dict[str, tuple[float, float]]) -> DataFrame:
    """Normalise numeric features to mean 0 and standard deviation 1."""
    scaled = {
        f"{name}_scaled": (F.col(f"{name}_log") - F.lit(mean)) / F.lit(std)
        for name, (mean, std) in scaler.items()
    }
    return reviews.withColumns(scaled)


def build_gold(
    silver: DataFrame, train_share: float, validation_share: float, category_count: int
) -> tuple[DataFrame, dict]:
    """Run all feature steps and return the gold table plus what was fitted.

    The fitted values (cut-off dates, categories, scaler) are returned so they
    can be saved next to the data: the same values must be reused when the
    model later scores new reviews.
    """
    labelled = add_numeric_features(add_label(silver))
    cutoffs = compute_cutoffs(labelled, train_share, validation_share)
    with_split = add_split(labelled, cutoffs)
    train = with_split.filter(F.col("split") == "train")

    categories = top_categories(train, category_count)
    scaler = fit_scaler(train)
    featured = apply_scaler(add_category_flags(with_split, categories), scaler)

    feature_columns = [category_column_name(c) for c in categories] + [
        f"{name}_scaled" for name in NUMERIC_COLUMNS
    ]
    gold = featured.select(
        "review_id", "date", "split", "label", "stars", "text", "city", "state", *feature_columns
    )
    fitted = {
        "validation_start": cutoffs.validation_start,
        "test_start": cutoffs.test_start,
        "categories": categories,
        "scaler": scaler,
        "feature_columns": feature_columns,
    }
    return gold, fitted
