from yelp_case.pipeline import join


def test_join_drops_non_restaurants_and_keeps_reviews_without_user(spark):
    reviews = spark.createDataFrame(
        [("r1", "u1", "b1"), ("r2", "u_missing", "b1"), ("r3", "u1", "b_dentist")],
        ["review_id", "user_id", "business_id"],
    )
    restaurants = spark.createDataFrame(
        [("b1", "Tucson", "AZ", ["Mexican"], 1, 4.5, 120)],
        "business_id string, city string, state string, categories array<string>, "
        "is_open int, business_stars double, business_review_count int",
    )
    users = spark.createDataFrame(
        [("u1", 10, 3.9, 2)],
        ["user_id", "user_review_count", "user_average_stars", "user_fans"],
    )

    joined = join.join_reviews(reviews, restaurants, users).collect()
    result = {row["review_id"]: row for row in joined}

    assert set(result) == {"r1", "r2"}  # r3 reviewed a non-restaurant
    assert result["r1"]["user_review_count"] == 10
    assert result["r2"]["user_review_count"] is None  # kept, user unknown
