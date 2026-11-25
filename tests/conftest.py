import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark():
    """One small Spark session shared by all tests (starting one takes seconds)."""
    session = (
        SparkSession.builder.master("local[2]")
        .appName("yelp-case-tests")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()
