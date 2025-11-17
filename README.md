# Distributed Feature Engineering Pipeline (MovieLens 20M)

This project demonstrates a scalable ETL and feature engineering pipeline built with **PySpark**, designed using **OOP principles** and tested with `pytest`.

It is structured to run locally but can be deployed to a distributed environment (Databricks, EMR, Dataproc, etc.) with minimal changes.

## Features

- Loads MovieLens-style ratings data (userId, movieId, rating, timestamp).
- Generates:
  - Movie-level features: average rating, number of ratings.
  - User-level features: average rating, number of ratings.
- Saves outputs as **Parquet** for efficient downstream ML and analytics.
- Organized with:
  - `src/` for pipeline code
  - `tests/` for unit tests (`pytest`)
  - `main.py` as a simple CLI entrypoint.

## Tech Stack

- Python 3.9+
- PySpark
- pytest
- Parquet

## Running Locally

1. Install dependencies:
   pip install -r requirements.txt


2. Run the pipeline:

    python main.py \
    --input-path path/to/ratings.csv \
    --input-format csv \
    --output-dir output/features

3. Run tests:
    pytest -q



## Next Steps / Future Work
Add user–movie interaction features (e.g. recency, frequency).
Integrate with BigQuery as a downstream storage layer.
Add CI (GitHub Actions) to run tests on each push.
Containerize with Docker for reproducible deployment.