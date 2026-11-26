"""Data quality checks: how complete, unique and valid is each raw table?

All checks run in Spark and return small pandas tables, because only the
summary (a few rows) has to fit in memory, never the data itself.
"""

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def null_profile(table: DataFrame) -> pd.DataFrame:
    """Count missing values per column in a single pass over the table."""
    total = table.count()
    # isNull() is True/False, cast to 1/0, and the sum is the number of missing values.
    # One select for all columns means Spark reads the data once, not once per column.
    null_counts = table.select(
        [F.sum(F.col(name).isNull().cast("long")).alias(name) for name in table.columns]
    ).first()
    rows = [
        {
            "column": name,
            "type": table.schema[name].dataType.simpleString(),
            # sum() over an empty table is NULL, so fall back to 0
            "missing": null_counts[name] or 0,
            "missing %": round(100 * (null_counts[name] or 0) / total, 3) if total else 0.0,
        }
        for name in table.columns
    ]
    return pd.DataFrame(rows)


def key_profile(table: DataFrame, key: str) -> dict[str, int]:
    """Check that the key column really identifies a row."""
    total = table.count()
    distinct = table.select(key).distinct().count()
    return {"rows": total, "distinct keys": distinct, "duplicate rows": total - distinct}


def validity_checks(reviews: DataFrame, business: DataFrame, users: DataFrame) -> pd.DataFrame:
    """Count rows that break a rule the data should obey."""
    review_dates = F.try_to_timestamp("date", F.lit("yyyy-MM-dd HH:mm:ss"))
    # left_anti keeps the reviews whose business_id (or user_id) has no match in the other table
    orphan_business = reviews.join(business, "business_id", "left_anti").count()
    orphan_user = reviews.join(users, "user_id", "left_anti").count()
    stars = F.col("stars")
    # length(trim(NULL)) is NULL and filter drops NULL rows, so missing text needs its own test
    empty_text = F.col("text").isNull() | (F.length(F.trim("text")) == 0)
    bad_user_stars = users.filter(~F.col("average_stars").between(1, 5)).count()
    negative_votes = reviews.filter("least(useful, funny, cool) < 0").count()
    checks = [
        ("review", "stars outside 1-5", reviews.filter(~stars.isin(1, 2, 3, 4, 5)).count()),
        ("review", "empty or missing text", reviews.filter(empty_text).count()),
        ("review", "date cannot be parsed", reviews.filter(review_dates.isNull()).count()),
        ("review", "negative vote counts", negative_votes),
        ("review", "business_id not in business", orphan_business),
        ("review", "user_id not in user", orphan_user),
        ("business", "no categories", business.filter(F.col("categories").isNull()).count()),
        ("business", "stars outside 1-5", business.filter((stars < 1) | (stars > 5)).count()),
        ("user", "average stars outside 1-5", bad_user_stars),
    ]
    return pd.DataFrame(checks, columns=["table", "rule", "rows breaking it"])
