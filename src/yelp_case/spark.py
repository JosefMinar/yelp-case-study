"""Create the Spark session in one place so every stage uses the same settings."""

import os
from pathlib import Path

import yaml
from pyspark.sql import SparkSession

# YELP_CONFIG lets a test or a sample run point at another config file.
CONFIG_PATH = Path(os.environ.get("YELP_CONFIG", "conf/config.yaml"))


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the YAML config file into a dictionary."""
    with path.open() as handle:
        return yaml.safe_load(handle)


def get_spark(app_name: str, config: dict | None = None) -> SparkSession:
    """Return a local Spark session configured from conf/config.yaml.

    Driver memory must be set before the Java process starts, which is why it
    is set here on the builder and not later with spark.conf.set.
    """
    settings = (config or load_config())["spark"]
    return (
        SparkSession.builder.appName(app_name)
        .master(settings["master"])
        .config("spark.driver.memory", settings["driver_memory"])
        .config("spark.sql.shuffle.partitions", settings["shuffle_partitions"])
        .config("spark.local.dir", settings["local_dir"])
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
