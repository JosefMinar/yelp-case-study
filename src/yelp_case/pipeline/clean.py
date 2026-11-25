"""Silver stage, part 1: fix types and remove rows we cannot use.

Every function is DataFrame in, DataFrame out, with no reading or writing,
so it can be unit-tested on a handful of rows.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

RESTAURANT_CATEGORY = "Restaurants"
VALID_STARS = (1, 2, 3, 4, 5)


def clean_reviews(reviews: DataFrame) -> DataFrame:
    """Return reviews with typed columns, valid stars, real text and unique ids.

    try_to_timestamp turns an unparseable date into NULL instead of raising,
    so one bad row cannot stop a seven-million-row job.
    """
    typed = reviews.withColumn("stars", F.col("stars").cast("int")).withColumn(
        "date", F.try_to_timestamp("date", F.lit("yyyy-MM-dd HH:mm:ss"))
    )
    usable = typed.filter(
        F.col("review_id").isNotNull()
        & F.col("date").isNotNull()
        & F.col("stars").isin(*VALID_STARS)
        & (F.length(F.trim(F.coalesce(F.col("text"), F.lit("")))) > 0)
    )
    return usable.dropDuplicates(["review_id"])


def clean_business(business: DataFrame) -> DataFrame:
    """Keep restaurants only and turn the category string into an array.

    The dataset mixes dentists, car repair and restaurants. One domain keeps
    the vocabulary of "good" and "bad" consistent for the sentiment model.
    Columns are renamed so they cannot be confused with review columns
    after the join.
    """
    with_categories = business.filter(F.col("business_id").isNotNull()).withColumn(
        "categories", F.split(F.coalesce(F.col("categories"), F.lit("")), r",\s*")
    )
    restaurants = with_categories.filter(F.array_contains("categories", RESTAURANT_CATEGORY))
    return restaurants.dropDuplicates(["business_id"]).withColumnsRenamed(
        {"stars": "business_stars", "review_count": "business_review_count"}
    )


def clean_users(users: DataFrame) -> DataFrame:
    """Return one row per user with typed and clearly named columns."""
    return (
        users.filter(F.col("user_id").isNotNull())
        .dropDuplicates(["user_id"])
        .withColumn("yelping_since", F.try_to_timestamp("yelping_since"))
        .withColumnsRenamed(
            {
                "review_count": "user_review_count",
                "average_stars": "user_average_stars",
                "fans": "user_fans",
            }
        )
    )
