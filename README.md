# Yelp restaurant reviews: pipeline, data report and a sentiment model

Case study for the AI Engineer role at Dataclair. One repository, three parts:

| Part | What | Where |
|---|---|---|
| 1 | Data pipeline, data quality report, sentiment model | `src/yelp_case/`, `reports/` |
| 2 | Development lifecycle of an ML product | slides 9-11 in [`docs/presentation.pdf`](docs/presentation.pdf) |
| 3 | Three-node Kubernetes cluster serving the model | [`k8s/README.md`](k8s/README.md), `apps/` |

The slides are in [`docs/presentation.pdf`](docs/presentation.pdf).

## The question

**Can we tell from its text whether a restaurant review is positive (4-5 stars) or negative
(1-2 stars), and which reviews does a simple model get wrong?**

It needs a join of three tables, text, imbalanced classes and a decision about leakage, and it
still fits one small model that can be explained line by line.

## Result in four lines

- 6,990,280 raw reviews become 4,181,363 model-ready rows (restaurants only, no 3-star reviews).
- The raw data is clean: no duplicates, no broken dates, 33 reviews from users missing in the
  user file, 103 businesses without categories.
- TF-IDF + logistic regression, trained on 300k older reviews, scores on the newest 100k reviews:
  **96.7 % accuracy, 97.1 % balanced accuracy, 97.8 % recall and 90.1 % precision on negative
  reviews**. Always answering "positive" gives 74.7 % accuracy and 50 % balanced accuracy.
- Details: [`reports/data_report.html`](reports/data_report.html) (download and open in a
  browser), [`reports/model_card.md`](reports/model_card.md).

## Data used, and what was left out

- Source: the official Yelp Open Dataset from
  [Kaggle](https://www.kaggle.com/yelp-dataset/yelp-dataset), unzipped into `data/raw/`.
- Five files, three used: `review` (text and stars), `business` (to keep restaurants and add
  categories) and `user` (how many reviews the author wrote).
- `tip` is left out because tips have no star rating, so there is no label to learn from.
  `checkin` is left out because it holds only visit timestamps, with no text and no rating.
- The data itself is not in the repository: the Yelp licence does not allow redistributing it.
  For the same reason `reports/errors.csv` (the 30 worst model errors, with review text) is not
  committed; `make evaluate` writes it.

## How it works

```
data/raw/*.json  --ingest-->  bronze  --clean + join-->  silver  --features-->  gold
                             (Parquet,                (one row per          (label, features,
                              typed,                   restaurant            train/validation/test
                              nothing dropped)         review)               split by time)
                                 |                        |                      |
                                 +---- data report -------+            train -> evaluate -> model card
```

- **Bronze**: raw files as Parquet with declared schemas. Later stages never parse JSON again.
- **Silver**: typed, de-duplicated, restaurants only, user and restaurant columns attached.
- **Gold**: label, cuisine flags, scaled numeric features, and a split by time.
- Every stage can be rerun on its own (`python -m yelp_case.pipeline.run silver gold`) and logs
  how many rows it kept. The counts feed the report, so nothing disappears silently.
- Three models are compared: always "positive", logistic regression on 18 metadata features
  (no text), and TF-IDF + logistic regression on the text. The metadata model shows how little
  the context says without the words (balanced accuracy 0.66 against 0.97).

## Run it

Needs [mise](https://mise.jdx.dev) (installs Java 17, uv, kind and kubectl) and the three Yelp
files in `data/raw/`.

```bash
make setup      # tools and locked dependencies
make test       # unit tests on small in-memory data
make pipeline   # raw -> bronze -> silver -> gold
make report     # reports/data_report.html
make train      # models/sentiment.joblib
make evaluate   # reports/model_card.md, metrics.json, errors.csv
```

Part 3 needs Docker: `make cluster deploy rollout-demo`, see [`k8s/README.md`](k8s/README.md).

## What ran, and what is only described

| | Status |
|---|---|
| Pipeline, report, model | Ran on the full data on a laptop (WSL, 8 cores, 16 GB) |
| Kubernetes | Ran locally on [kind](https://kind.sigs.k8s.io): 1 control plane + 2 workers, rolling update under load, rollback and a node failure. Rerun from this repository on 27 Nov: 177 requests during update and rollback, 0 failed |
| CI on GitHub | `.github/workflows/ci.yml` runs lint and tests on every push: [Actions](https://github.com/JosefMinar/yelp-case-study/actions) |
| CI on Azure | `azure-pipelines.yml` has the same steps for Azure Repos. It has never run: I have no Azure DevOps account |
| Build, push and deploy from a pipeline | Described in `k8s/README.md` section 3. Locally `make deploy` does the same steps by hand (`kind load` instead of a registry) |

## Structure

```
conf/config.yaml          every path and setting; nothing is hard-coded
src/yelp_case/
  spark.py                one place that creates the Spark session
  pipeline/               schemas, bronze, clean, join, gold, run
  report/                 quality checks, statistics, charts, build (HTML)
  model/                  data sampling, train, evaluate
tests/                    unit tests for every stage, on a few made-up rows
apps/, k8s/               the two services and the cluster definition (Part 3)
docs/presentation.pdf     the slides (Part 2 is on slides 9-11)
docs/decisions/           three short records of why things are the way they are
pipeline.ipynb            exploration notebook used while building (aggregates only)
```

## Decisions worth a look

1. [Problem and label](docs/decisions/0001-problem-and-label.md)
2. [Split by time, fit on train only, drop leaky columns](docs/decisions/0002-time-split-and-leakage.md)
3. [PySpark for data, scikit-learn for the model](docs/decisions/0003-spark-for-data-sklearn-for-model.md)

## Limits and next steps

- The model counts words; it does not understand sarcasm or mixed reviews.
- Next: compare with a small pretrained language model on the same frozen test set (quality,
  cost per 1,000 reviews, latency); track experiments in MLflow; run the pipeline on Databricks;
  score drift monthly on new reviews.
