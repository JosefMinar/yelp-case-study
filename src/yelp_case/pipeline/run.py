"""Run the pipeline: ``python -m yelp_case.pipeline.run [stage ...]``.

Stages: ingest (bronze), silver (clean + join), gold (features).
Each stage reads the previous layer from disk and overwrites its own output,
so any stage can be rerun on its own and always gives the same result.
Row counts of every step are saved to ``reports/pipeline_counts.json``;
the data quality report reads them to show what was dropped and why.
"""

import argparse
import json
import logging
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from yelp_case.pipeline import clean, features, ingest, join
from yelp_case.spark import get_spark, load_config

STAGES = ("ingest", "silver", "gold")
log = logging.getLogger("pipeline")


def run_silver(spark: SparkSession, paths: dict) -> dict[str, int]:
    """Clean the three bronze tables, join them and write silver."""
    bronze = Path(paths["bronze"])
    raw_reviews = spark.read.parquet(str(bronze / "review"))
    reviews = clean.clean_reviews(raw_reviews).cache()
    restaurants = clean.clean_business(spark.read.parquet(str(bronze / "business"))).cache()
    users = clean.clean_users(spark.read.parquet(str(bronze / "user")))

    joined = join.join_reviews(reviews, restaurants, users)
    target = str(Path(paths["silver"]) / "reviews")
    joined.write.mode("overwrite").parquet(target)
    silver = spark.read.parquet(target)

    counts = {
        "reviews_raw": raw_reviews.count(),
        "reviews_clean": reviews.count(),
        "restaurants": restaurants.count(),
        "silver_rows": silver.count(),
        "silver_missing_user": silver.filter(F.col("user_review_count").isNull()).count(),
    }
    counts["reviews_dropped_in_cleaning"] = counts["reviews_raw"] - counts["reviews_clean"]
    counts["reviews_not_restaurants"] = counts["reviews_clean"] - counts["silver_rows"]
    # A join against unique keys can only keep or drop rows, never add them.
    assert counts["silver_rows"] <= counts["reviews_clean"], "join duplicated reviews"
    return counts


def run_gold(spark: SparkSession, paths: dict, settings: dict) -> dict[str, int]:
    """Build features from silver and write gold plus the fitted values."""
    silver = spark.read.parquet(str(Path(paths["silver"]) / "reviews"))
    gold, fitted = features.build_gold(
        silver, settings["train_share"], settings["validation_share"], settings["category_count"]
    )
    target = Path(paths["gold"])
    gold.write.mode("overwrite").partitionBy("split").parquet(str(target / "reviews"))
    (target / "fitted.json").write_text(json.dumps(fitted, indent=2))

    written = spark.read.parquet(str(target / "reviews"))
    counts = {"gold_rows": written.count()}
    counts["neutral_reviews_dropped"] = silver.count() - counts["gold_rows"]
    for row in written.groupBy("split", "label").count().collect():
        counts[f"gold_{row['split']}_label_{row['label']}"] = row["count"]
    return counts


def save_counts(new_counts: dict[str, int], reports_dir: str) -> None:
    """Merge this run's counts into the JSON file kept between stages."""
    path = Path(reports_dir) / "pipeline_counts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = json.loads(path.read_text()) if path.exists() else {}
    counts.update(new_counts)
    path.write_text(json.dumps(counts, indent=2))


def main() -> None:
    """Parse the stage names and run them in order."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stages", nargs="*", metavar="stage", help=f"any of {STAGES}; default all")
    stages = parser.parse_args().stages or STAGES
    if unknown := set(stages) - set(STAGES):
        parser.error(f"unknown stage(s): {sorted(unknown)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    config = load_config()
    paths = config["paths"]
    spark = get_spark("yelp-pipeline", config)
    spark.sparkContext.setLogLevel("ERROR")

    for stage in STAGES:
        if stage not in stages:
            continue
        log.info("stage %s: start", stage)
        if stage == "ingest":
            counts = ingest.run(spark, paths["raw"], paths["bronze"])
        elif stage == "silver":
            counts = run_silver(spark, paths)
        else:
            counts = run_gold(spark, paths, config["features"])
        for name, value in counts.items():
            log.info("  %s = %s", name, f"{value:,}")
        save_counts(counts, paths["reports"])
    spark.stop()


if __name__ == "__main__":
    main()
