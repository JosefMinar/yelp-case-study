"""Bronze stage: raw Yelp JSON to Parquet, nothing dropped and nothing fixed.

Parquet is columnar and typed, so every later stage reads only the columns
it needs and starts in seconds instead of parsing JSON again.
"""

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructType

from yelp_case.pipeline.schemas import SCHEMAS

RAW_FILE_PATTERN = "yelp_academic_dataset_{name}.json"


def read_raw(spark: SparkSession, path: str, schema: StructType) -> DataFrame:
    """Read one JSON-lines file with a declared schema.

    A line that does not parse becomes a row of NULLs instead of failing the
    job. The clean stage counts and removes such rows.
    """
    return spark.read.schema(schema).json(path)


def run(spark: SparkSession, raw_dir: str, bronze_dir: str) -> dict[str, int]:
    """Write review, business and user as Parquet and return their row counts."""
    counts = {}
    for name, schema in SCHEMAS.items():
        source = str(Path(raw_dir) / RAW_FILE_PATTERN.format(name=name))
        target = str(Path(bronze_dir) / name)
        read_raw(spark, source, schema).write.mode("overwrite").parquet(target)
        counts[f"bronze_{name}_rows"] = spark.read.parquet(target).count()
    return counts
