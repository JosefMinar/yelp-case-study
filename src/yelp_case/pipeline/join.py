"""Silver stage, part 2: one wide table, one row per restaurant review."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def join_reviews(reviews: DataFrame, restaurants: DataFrame, users: DataFrame) -> DataFrame:
    """Attach restaurant and user columns to each review.

    * Inner join to restaurants: it is also the filter that drops reviews of
      non-restaurant businesses. The restaurant table is small (tens of
      thousands of rows), so it is broadcast to every task and the large
      review table is never shuffled for this join.
    * Left join to users: a review stays even if its author is missing from
      the user file; its user columns are then null and counted in the report.

    Both lookup tables are unique on their key (see the clean stage), so the
    result can never have more rows than ``reviews``.
    """
    business_columns = restaurants.select(
        "business_id",
        "city",
        "state",
        "categories",
        "is_open",
        "business_stars",
        "business_review_count",
    )
    user_columns = users.select("user_id", "user_review_count", "user_average_stars", "user_fans")
    return reviews.join(F.broadcast(business_columns), on="business_id", how="inner").join(
        user_columns, on="user_id", how="left"
    )
