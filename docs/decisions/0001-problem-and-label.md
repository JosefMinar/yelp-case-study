# 1. Problem and label

**Decision.** Predict whether a restaurant review is positive (4-5 stars) or negative (1-2 stars)
from its text. Three-star reviews are dropped. Only businesses with the category "Restaurants".

**Why.**
- The assignment asks for a toy problem that is "not too easy, not too hard". This one needs a
  join, text handling, class imbalance and a leakage decision, and still fits one small model.
- One business domain keeps the language consistent: "cold" is bad for soup, fine for an ice
  cream shop, and irrelevant for a dentist.
- Three stars is mixed opinion. Assigning it to either class would add label noise.

**Consequences.**
- The model cannot say "neutral". A product would add a third class or a confidence band.
- About a third of the raw reviews are out of scope by design (see the funnel in the data report).
