from yelp_case.pipeline import clean
from yelp_case.pipeline.schemas import BUSINESS_SCHEMA, REVIEW_SCHEMA, USER_SCHEMA


def test_clean_reviews_removes_unusable_rows(spark):
    good = ("r1", "u1", "b1", 5.0, 0, 0, 0, "Great tacos", "2020-01-02 10:00:00")
    rows = [
        good,
        good,  # exact duplicate
        ("r2", "u1", "b1", 4.0, 0, 0, 0, "   ", "2020-01-02 10:00:00"),  # empty text
        ("r3", "u1", "b1", 4.0, 0, 0, 0, "Fine", "not a date"),  # bad date
        ("r4", "u1", "b1", 9.0, 0, 0, 0, "Fine", "2020-01-02 10:00:00"),  # impossible stars
        (None, None, None, None, None, None, None, None, None),  # unparseable line
    ]
    reviews = spark.createDataFrame(rows, schema=REVIEW_SCHEMA)

    result = clean.clean_reviews(reviews).collect()

    assert [row["review_id"] for row in result] == ["r1"]
    assert result[0]["stars"] == 5
    assert result[0]["date"].year == 2020


def test_clean_business_keeps_only_restaurants(spark):
    rows = [
        ("b1", "Taco Place", "Tucson", "AZ", 4.5, 120, 1, "Mexican, Restaurants"),
        ("b2", "Smile Dental", "Tucson", "AZ", 5.0, 10, 1, "Dentists, Health & Medical"),
        ("b3", "No Categories", "Tucson", "AZ", 3.0, 5, 1, None),
        ("b4", "Restaurants Supply", "Tucson", "AZ", 4.0, 8, 1, "Restaurants Supply Co"),
    ]
    business = spark.createDataFrame(rows, schema=BUSINESS_SCHEMA)

    result = clean.clean_business(business).collect()

    assert [row["business_id"] for row in result] == ["b1"]
    assert result[0]["categories"] == ["Mexican", "Restaurants"]
    assert result[0]["business_review_count"] == 120


def test_clean_users_keeps_one_row_per_user(spark):
    rows = [
        ("u1", 10, "2007-01-25 16:47:26", 3.9, 2),
        ("u1", 10, "2007-01-25 16:47:26", 3.9, 2),  # duplicate
        (None, 5, "2010-03-01 10:00:00", 4.0, 0),  # no id
    ]
    users = spark.createDataFrame(rows, schema=USER_SCHEMA)

    result = clean.clean_users(users).collect()

    assert len(result) == 1
    assert result[0]["user_review_count"] == 10
    assert result[0]["yelping_since"].year == 2007
