# yelp-case (Josef's build)

Case study for the AI Engineer role at Dataclair. Written step by step by Josef, with Claude as coach.
The earlier reference build is in `~/src/yelp-case`.

Data: the official Yelp dataset from Kaggle, unzipped into `data/raw/`.

    make setup      # once
    make test       # unit tests on tiny in-memory data
    make pipeline   # raw JSON -> bronze -> silver -> gold
    make lab        # Jupyter Lab for experiments
