# Model card: restaurant review sentiment

**Question.** Is a restaurant review positive (4-5 stars) or negative (1-2 stars), judged from
its text? Three-star reviews are out of scope.

**Model.** TF-IDF (words and word pairs, 50,000 features) +
logistic regression. Trained 2026-11-26T20:13:25+00:00 on 299,540 reviews written
between 2005-03-02 and 2019-10-04.

**Test data.** 100,125 reviews sampled from the newest 10 % of the data
(2020-11-29 to 2022-01-19); never used in training.

## Results

| split | model | accuracy | balanced acc. | neg. precision | neg. recall | neg. F1 | ROC AUC |
|---|---|---|---|---|---|---|---|
| validation | majority | 0.763 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |
| validation | metadata | 0.643 | 0.664 | 0.367 | 0.704 | 0.483 | 0.727 |
| validation | text | 0.966 | 0.969 | 0.892 | 0.975 | 0.932 | 0.995 |
| test | majority | 0.747 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |
| test | metadata | 0.636 | 0.663 | 0.383 | 0.716 | 0.499 | 0.725 |
| test | text | 0.967 | 0.971 | 0.901 | 0.978 | 0.938 | 0.995 |

`majority` always answers "positive". `metadata` uses cuisine flags, text length and review
counts but not the text. `text` is the model.

## Confusion matrix of the text model on the test sample

| | predicted negative | predicted positive |
|---|---|---|
| **really negative** | 24,741 | 555 |
| **really positive** | 2,722 | 72,107 |

## Limits

- English restaurant reviews from a few North American metro areas only.
- Words are counted, not understood: sarcasm, and praise for the food next to a complaint about
  the service, are the typical errors. `make evaluate` writes the 30 worst to
  `reports/errors.csv`, which is not committed because it holds Yelp review texts.
- Stars are the label, and people use stars differently; some "errors" are odd labels.
- Language drifts. The gap between validation and test scores shows how fast; retraining and
  re-scoring on recent reviews should be scheduled.
