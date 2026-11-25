"""Explicit schemas for the three Yelp files we use.

Declared so Spark reads only the columns we need, skips a full extra pass
over the JSON to guess types, and gets the same types on every run.
"""

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

REVIEW_SCHEMA = StructType(
    [
        StructField("review_id", StringType()),
        StructField("user_id", StringType()),
        StructField("business_id", StringType()),
        StructField("stars", DoubleType()),  # written as 3.0; Integer would read NULL
        StructField("useful", IntegerType()),
        StructField("funny", IntegerType()),
        StructField("cool", IntegerType()),
        StructField("text", StringType()),
        StructField("date", StringType()),  # JSON has no date type; parsed in clean
    ]
)

BUSINESS_SCHEMA = StructType(
    [
        StructField("business_id", StringType()),
        StructField("name", StringType()),
        StructField("city", StringType()),
        StructField("state", StringType()),
        StructField("stars", DoubleType()),
        StructField("review_count", IntegerType()),
        StructField("is_open", IntegerType()),
        StructField("categories", StringType()),  # one comma-separated string
    ]
)

USER_SCHEMA = StructType(
    [
        StructField("user_id", StringType()),
        StructField("review_count", IntegerType()),
        StructField("yelping_since", StringType()),
        StructField("average_stars", DoubleType()),
        StructField("fans", IntegerType()),
    ]
)

SCHEMAS = {"review": REVIEW_SCHEMA, "business": BUSINESS_SCHEMA, "user": USER_SCHEMA}
