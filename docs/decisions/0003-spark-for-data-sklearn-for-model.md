# 3. PySpark for data, scikit-learn for the model

**Decision.** All data processing and the report aggregates run in PySpark. The model is a
scikit-learn pipeline trained on a random sample of the training split.

**Why.**
- The raw data is about 9 GB of JSON. It does not fit comfortably in pandas on a laptop, and the
  same PySpark code runs unchanged on a cluster (for example Azure Databricks).
- A linear model on TF-IDF features stops improving long before seven million reviews; a few
  hundred thousand are enough, and scikit-learn trains that in minutes with far less code than
  Spark MLlib. Sample size is a config value, so this is easy to check.
- Simple first: the baseline makes any later, heavier model prove its value.

**Consequences.**
- Training does not scale past one machine. If it had to, the same two steps exist in Spark MLlib
  (`HashingTF`/`IDF` + `LogisticRegression`), or the sample grows.
