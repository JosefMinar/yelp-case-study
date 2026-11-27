# 2. Split by time, fit on train only, drop leaky columns

**Decision.**
- Train on the oldest 80 % of reviews, validate on the next 10 %, test on the newest 10 %.
- Everything that is learned from data in the feature stage (top categories, means and standard
  deviations for scaling) is learned from the training rows only.
- `business_stars` and `user_average_stars` are not used as features.

**Why.**
- In use, a model always scores reviews written after it was trained. A random split would test
  on the past and report a number we would not see in production.
- A random split also puts reviews by the same very active users on both sides.
- A restaurant's average stars and a user's average stars already include the review we are
  predicting. Using them would let the model read part of the answer (target leakage).

**Consequences.**
- Test scores are slightly lower and more honest than with a random split.
- The fitted values are saved (`data/gold/fitted.json`) because scoring new data must reuse them.
