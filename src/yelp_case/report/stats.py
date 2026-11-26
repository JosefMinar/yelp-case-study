"""Descriptive statistics for the report, each one answering a single question."""

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def stars_distribution(reviews: DataFrame) -> pd.DataFrame:
    """How are the star ratings distributed?"""
    return reviews.groupBy("stars").count().orderBy("stars").toPandas()


def reviews_per_year(reviews: DataFrame) -> pd.DataFrame:
    """How did the number of reviews and the average rating change over time?"""
    return (
        reviews.groupBy(F.year("date").alias("year"))
        .agg(F.count("*").alias("count"), F.avg("stars").alias("average_stars"))
        .orderBy("year")
        .toPandas()
    )


def text_length_by_stars(reviews: DataFrame) -> pd.DataFrame:
    """Do unhappy customers write longer reviews?"""
    length = F.length("text")
    return (
        reviews.groupBy("stars")
        .agg(
            F.percentile_approx(length, 0.25).alias("p25"),
            F.percentile_approx(length, 0.5).alias("median"),
            F.percentile_approx(length, 0.75).alias("p75"),
        )
        .orderBy("stars")
        .toPandas()
    )


def top_categories(reviews: DataFrame, how_many: int = 15) -> pd.DataFrame:
    """Which cuisines get the most reviews, and how are they rated?"""
    return (
        reviews.select(F.explode("categories").alias("category"), "stars")
        .filter(~F.col("category").isin("Restaurants", "Food", ""))
        .groupBy("category")
        .agg(F.count("*").alias("count"), F.avg("stars").alias("average_stars"))
        .orderBy(F.desc("count"))
        .limit(how_many)
        .toPandas()
    )


def reviews_per_user(reviews: DataFrame) -> pd.DataFrame:
    """Do a few users write most of the reviews?"""
    per_user = reviews.groupBy("user_id").count()
    bucket = (
        F.when(F.col("count") == 1, "1")
        .when(F.col("count") <= 5, "2-5")
        .when(F.col("count") <= 20, "6-20")
        .when(F.col("count") <= 100, "21-100")
        .otherwise("100+")
    )
    order = ["1", "2-5", "6-20", "21-100", "100+"]
    result = (
        per_user.groupBy(bucket.alias("reviews written"))
        .agg(F.count("*").alias("users"), F.sum("count").alias("reviews"))
        .toPandas()
    )
    # reindex keeps the buckets in order and shows an empty bucket as 0 instead of failing
    return result.set_index("reviews written").reindex(order, fill_value=0).reset_index()


def label_balance(gold: DataFrame) -> pd.DataFrame:
    """How balanced are the classes in each split, and what dates does each cover?"""
    return (
        gold.groupBy("split")
        .agg(
            F.count("*").alias("rows"),
            F.avg("label").alias("positive share"),
            F.min("date").alias("from"),
            F.max("date").alias("to"),
        )
        .toPandas()
        .set_index("split")
        .loc[["train", "validation", "test"]]
        .reset_index()
    )


def top_states(reviews: DataFrame, how_many: int = 10) -> pd.DataFrame:
    """Where do the reviews come from?"""
    return reviews.groupBy("state").count().orderBy(F.desc("count")).limit(how_many).toPandas()
