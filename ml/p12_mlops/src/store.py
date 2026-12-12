"""A feature store in miniature, on DuckDB: what Feast does, small enough to read.

A feature store keeps the columns a model uses in one place and serves them two ways. *Offline*, for training:
given customers and the date each was scored, return the values **as they were on that date** (a point-in-time
join). *Online*, for the service: the latest values of one customer, in a lookup that takes microseconds. Because
both come from the same tables, training and serving see the same definition of every column.
Feast is not installed here; `deploy/feature_repo.py` shows the same definitions written for Feast.
"""
from __future__ import annotations

import duckdb
import pandas as pd


class FeatureStore:
    def __init__(self, entity: str = "customer_id", timestamp: str = "scored_on"):
        self.db = duckdb.connect(":memory:")
        self.entity, self.timestamp = entity, timestamp
        self.online: dict[int, dict] = {}
        self.views: dict[str, list[str]] = {}

    def ingest(self, view: str, frame: pd.DataFrame) -> None:
        """Append rows to a feature view: one row per customer and date on which the values were observed."""
        self.db.register("incoming", frame)
        if view in self.views:
            self.db.execute(f'INSERT INTO "{view}" SELECT * FROM incoming')
        else:
            self.db.execute(f'CREATE TABLE "{view}" AS SELECT * FROM incoming')
            self.views[view] = [c for c in frame.columns if c not in (self.entity, self.timestamp)]
        self.db.unregister("incoming")

    def historical(self, view: str, entities: pd.DataFrame, as_of: str = "event_time") -> pd.DataFrame:
        """Point-in-time join: for each customer, the newest row observed on or before his own date. Never a later one."""
        self.db.register("asked", entities)
        out = self.db.execute(
            f'SELECT a.*, f.* EXCLUDE ({self.entity}) FROM asked a ASOF LEFT JOIN "{view}" f '
            f"ON a.{self.entity} = f.{self.entity} AND a.{as_of} >= f.{self.timestamp} ORDER BY a.{self.entity}").df()
        self.db.unregister("asked")
        return out

    def latest(self, view: str, entities: pd.DataFrame) -> pd.DataFrame:
        """The careless join: the newest row of each customer, whatever its date. This is how the future leaks into training."""
        self.db.register("asked", entities)
        out = self.db.execute(
            f'SELECT a.*, f.* EXCLUDE ({self.entity}) FROM asked a LEFT JOIN (SELECT * FROM "{view}" '
            f"QUALIFY row_number() OVER (PARTITION BY {self.entity} ORDER BY {self.timestamp} DESC) = 1) f USING ({self.entity}) ORDER BY a.{self.entity}").df()
        self.db.unregister("asked")
        return out

    def materialize(self, view: str, until) -> int:
        """Copy the newest row of every customer observed up to `until` into the online lookup."""
        rows = self.db.execute(
            f'SELECT * FROM "{view}" WHERE {self.timestamp} <= ? QUALIFY row_number() OVER (PARTITION BY {self.entity} ORDER BY {self.timestamp} DESC) = 1',
            [pd.Timestamp(until)]).df()
        self.online.update({int(r[self.entity]): r for r in rows.to_dict("records")})
        return len(rows)

    def get_online(self, customer_id: int) -> dict:
        return self.online[int(customer_id)]
