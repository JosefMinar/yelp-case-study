"""Load a reproducible sample of one split of the gold table into pandas.

Spark does the sampling so the full table never has to fit in memory;
scikit-learn then works on a few hundred thousand rows, which it handles well.
"""

import json
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def load_fitted(gold_dir: str) -> dict:
    """Read the values fitted by the gold stage (feature names, cut-off dates)."""
    return json.loads((Path(gold_dir) / "fitted.json").read_text())


def load_split(
    spark: SparkSession, gold_dir: str, split: str, rows: int, seed: int
) -> pd.DataFrame:
    """Return about ``rows`` randomly chosen reviews of one split."""
    table = spark.read.parquet(str(Path(gold_dir) / "reviews")).filter(F.col("split") == split)
    fraction = min(1.0, rows / table.count())
    return table.sample(fraction=fraction, seed=seed).toPandas()
