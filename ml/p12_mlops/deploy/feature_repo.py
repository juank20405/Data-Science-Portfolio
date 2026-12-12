"""The same feature view written for Feast. SHOWN, NOT RUN: Feast is not installed where this page is built.

`src/store.py` does the two things that matter (a point-in-time join for training, a latest-value lookup for the
service) on DuckDB and is what the notebook runs.
"""
from datetime import timedelta

from feast import Entity, FeatureStore, FeatureView, Field, FileSource
from feast.types import Float32, Int64, String

customer = Entity(name="customer", join_keys=["customer_id"])
source = FileSource(path="data/customer_features.parquet", timestamp_field="scored_on")

customer_features = FeatureView(
    name="customer",
    entities=[customer],
    ttl=timedelta(days=45),                      # a value older than this is treated as missing, not served
    schema=[Field(name="tenure_months", dtype=Int64), Field(name="monthly_charge", dtype=Float32), Field(name="hours_watched_30d", dtype=Float32),
            Field(name="plan", dtype=String), Field(name="contract", dtype=String)],   # ... and the other 19 columns
    source=source,
)

store = FeatureStore(repo_path=".")
# training: the values as they were on each customer's own date
# training_table = store.get_historical_features(entity_df=customers_and_dates, features=["customer:tenure_months", "customer:plan"]).to_df()
# serving: copy the newest values to the online store, then look one customer up
# store.materialize_incremental(end_date=now)
# row = store.get_online_features(features=["customer:tenure_months", "customer:plan"], entity_rows=[{"customer_id": 5000199}]).to_dict()
