"""Build the data report: ``python -m yelp_case.report.build``.

Reads bronze (to judge the quality of the raw data), silver and gold (to
describe what the model will see) and writes one self-contained HTML file.
Nothing in the report is typed by hand: every number is computed here, so
the report can be regenerated whenever the data changes.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from yelp_case.report import charts, quality, stats
from yelp_case.spark import get_spark, load_config

KEYS = {"review": "review_id", "business": "business_id", "user": "user_id"}

DATA_USED = """<p>The Kaggle Yelp Open Dataset has five files. Three are used:
<code>review</code> (text and stars), <code>business</code> (to keep restaurants and add
their category) and <code>user</code> (review count of the author). Two are left out on
purpose: <code>tip</code> holds short tips with no star rating, so it has no label to learn
from, and <code>checkin</code> holds only visit timestamps per business, with no text and no
rating.</p>"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Yelp restaurant reviews: data report</title>
<style>
 body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 860px; margin: 2rem auto;
        padding: 0 1rem; color: #1c1e21; }}
 h1 {{ font-size: 1.6rem; }} h2 {{ margin-top: 2.2rem; border-bottom: 1px solid #ddd; }}
 table {{ border-collapse: collapse; margin: .6rem 0 1.2rem; font-size: 14px; }}
 th, td {{ padding: .25rem .7rem; border-bottom: 1px solid #e3e3e3; text-align: right; }}
 th:first-child, td:first-child {{ text-align: left; }}
 img {{ max-width: 100%; }} .note {{ color: #555; }} li {{ margin: .3rem 0; }}
</style></head><body>
<h1>Yelp restaurant reviews: data report</h1>
<p class="note">Generated {generated} by <code>yelp_case.report.build</code>.</p>
{body}
</body></html>
"""


def html_table(table: pd.DataFrame) -> str:
    """Render a small pandas table with thousands separators."""
    return table.to_html(
        index=False,
        border=0,
        float_format=lambda v: f"{v:,.3f}",
        na_rep="-",
        formatters={c: "{:,}".format for c in table.select_dtypes("integer")},
    )


def image(encoded_png: str) -> str:
    """Wrap a base64 PNG in an image tag."""
    return f'<p><img alt="chart" src="data:image/png;base64,{encoded_png}"></p>'


def funnel_table(counts: dict) -> pd.DataFrame:
    """Show how many rows each pipeline step kept, so nothing disappears silently."""
    steps = [
        ("Reviews in the raw file", counts["reviews_raw"]),
        ("after cleaning (bad date, empty text, duplicates)", counts["reviews_clean"]),
        ("after keeping restaurants only", counts["silver_rows"]),
        ("after dropping 3-star reviews (final dataset)", counts["gold_rows"]),
    ]
    table = pd.DataFrame(steps, columns=["step", "rows"])
    shares = 100 * table["rows"] / counts["reviews_raw"]
    table["share of raw"] = [f"{share:.1f} %" for share in shares]
    return table


def findings(star_table, year_table, length_table, user_table, balance_table, counts) -> list[str]:
    """Turn the computed numbers into the sentences a reader should remember."""
    total = star_table["count"].sum()
    share = {int(r["stars"]): r["count"] / total for _, r in star_table.iterrows()}
    median = {int(r["stars"]): r["median"] for _, r in length_table.iterrows()}
    heavy = user_table[user_table["reviews written"].isin(["21-100", "100+"])]
    balance = balance_table.set_index("split")["positive share"]
    peak = year_table.loc[year_table["count"].idxmax()]
    # If the data ends partway through its last year, that year is left out of the comparison:
    # a few weeks of reviews would always look like the largest fall.
    last_day = pd.Timestamp(balance_table.set_index("split").loc["test", "to"])
    ends_mid_year = (last_day.month, last_day.day) != (12, 31)
    full_years = year_table[year_table["year"] < last_day.year] if ends_mid_year else year_table
    fall = full_years.loc[full_years["count"].diff().idxmin()]
    return [
        f"Ratings lean positive: {share[4] + share[5]:.0%} of restaurant reviews have 4 or 5 "
        f"stars, {share[1] + share[2]:.0%} have 1 or 2, and {share[3]:.0%} sit in the middle. "
        f'A model that always answers "positive" is already right {balance["test"]:.0%} of '
        "the time on the test set, so accuracy alone is a misleading score.",
        f"Unhappy customers write more: the median 1-star review has {median[1]:,.0f} "
        f"characters and the median 2-star review {median[2]:,.0f}, against {median[5]:,.0f} "
        "for 5 stars. Text length is a weak but real signal.",
        f"A few users dominate: {heavy['users'].sum() / user_table['users'].sum():.1%} of users "
        f"(more than 20 reviews each) wrote "
        f"{heavy['reviews'].sum() / user_table['reviews'].sum():.1%} of the reviews. "
        "A random split would put the same heavy users in train and test.",
        f"The data drifts over time: review volume peaks in {int(peak['year'])} "
        f"({int(peak['count']):,} reviews), falls hardest in {int(fall['year'])} "
        f"({int(fall['count']):,}), and the share of "
        f"positive reviews moves from {balance['train']:.1%} (train) to {balance['test']:.1%} "
        "(test). This is why the split is by time.",
        f"The raw data is clean: cleaning removed {counts['reviews_dropped_in_cleaning']:,} of "
        f"{counts['reviews_raw']:,} reviews, and {counts['silver_missing_user']:,} reviews have "
        "no matching user. The big reductions are deliberate scope choices (restaurants only, "
        "no 3-star reviews), not data problems.",
        "Restaurant and user average stars are excluded from the features: both already "
        "include the review being predicted (target leakage).",
    ]


def main() -> None:
    """Compute every table and chart, then write the HTML file."""
    config = load_config()
    paths = config["paths"]
    spark = get_spark("yelp-report", config)
    spark.sparkContext.setLogLevel("ERROR")

    bronze = {name: spark.read.parquet(str(Path(paths["bronze"]) / name)) for name in KEYS}
    silver = spark.read.parquet(str(Path(paths["silver"]) / "reviews")).cache()
    gold = spark.read.parquet(str(Path(paths["gold"]) / "reviews"))
    counts = json.loads((Path(paths["reports"]) / "pipeline_counts.json").read_text())

    star_table = stats.stars_distribution(silver)
    year_table = stats.reviews_per_year(silver)
    length_table = stats.text_length_by_stars(silver)
    category_table = stats.top_categories(silver)
    user_table = stats.reviews_per_user(silver)
    state_table = stats.top_states(silver)
    balance_table = stats.label_balance(gold)

    body = ["<h2>1. What to remember</h2><ol>"]
    body += [
        f"<li>{sentence}</li>"
        for sentence in findings(
            star_table, year_table, length_table, user_table, balance_table, counts
        )
    ]
    body.append("</ol>")

    body.append("<h2>2. From raw file to model-ready dataset</h2>")
    body.append(DATA_USED)
    body.append(html_table(funnel_table(counts)))
    body.append(html_table(balance_table))

    body.append("<h2>3. Data quality of the raw tables</h2>")
    for name, key in KEYS.items():
        profile = quality.key_profile(bronze[name], key)
        summary = ", ".join(f"{label}: {value:,}" for label, value in profile.items())
        body.append(f"<h3>{name}</h3><p>{summary}</p>")
        body.append(html_table(quality.null_profile(bronze[name])))
    body.append("<h3>Rules the data should obey</h3>")
    typed_reviews = bronze["review"].withColumn("stars", F.col("stars").cast("int"))
    body.append(
        html_table(quality.validity_checks(typed_reviews, bronze["business"], bronze["user"]))
    )

    body.append("<h2>4. Restaurant reviews in pictures</h2>")
    body.append(
        image(
            charts.bar(
                star_table,
                "stars",
                "count",
                "Most restaurant reviews are positive",
                "reviews",
            )
        )
    )
    body.append(
        image(
            charts.line_with_second_axis(
                year_table,
                "year",
                "count",
                "average_stars",
                "Review volume and average rating change over the years",
            )
        )
    )
    body.append(
        image(
            charts.range_by_group(
                length_table,
                "stars",
                "Lower ratings come with longer reviews (median, 25-75 %)",
                "characters",
            )
        )
    )
    body.append(
        image(
            charts.horizontal_bar(
                category_table, "category", "count", "Most reviewed categories", "reviews"
            )
        )
    )
    body.append(
        image(
            charts.horizontal_bar(
                category_table,
                "category",
                "average_stars",
                "Average rating by category",
                "stars",
                decimals=1,
            )
        )
    )
    body.append(
        image(
            charts.bar(
                user_table,
                "reviews written",
                "reviews",
                "Reviews by how active their author is",
                "reviews",
            )
        )
    )
    body.append(html_table(user_table))
    body.append(
        image(
            charts.horizontal_bar(
                state_table,
                "state",
                "count",
                "Reviews come from a handful of metro areas",
                "reviews",
            )
        )
    )

    target = Path(paths["reports"]) / "data_report.html"
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    target.write_text(PAGE.format(generated=generated, body="\n".join(body)))
    print(f"report written to {target}")
    spark.stop()


if __name__ == "__main__":
    main()
