"""Table storage backends.

LocalStore       Parquet files in a folder (local development / tests).
SparkStore       Unity Catalog Delta tables from a Databricks notebook or Job.
SqlWarehouseStore Unity Catalog tables from the Databricks App via a SQL warehouse.

All tables are long-format so ticker symbols such as M&M or BAJAJ-AUTO never become Delta
column names.
"""

from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np
import pandas as pd


def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    """Make a DataFrame safe for Parquet / Delta: no Periods, no mixed object columns."""
    d = df.copy()
    for c in d.columns:
        s = d[c]
        if isinstance(s.dtype, pd.PeriodDtype):
            d[c] = s.astype(str)
        elif pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        else:
            def conv(v):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return None
                if isinstance(v, pd.Timestamp):
                    return v.isoformat()
                if isinstance(v, (list, dict, tuple)):
                    return json.dumps(v, default=str)
                return str(v)
            # datetime-like object columns
            if s.map(lambda v: isinstance(v, pd.Timestamp) or v is None or v is pd.NaT).all() and s.notna().any():
                d[c] = pd.to_datetime(s)
            else:
                d[c] = s.map(conv).astype(object)
    d.columns = [str(c) for c in d.columns]
    return d


class LocalStore:
    def __init__(self, folder: str):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def _p(self, name):
        return os.path.join(self.folder, f"{name}.parquet")

    def exists(self, name) -> bool:
        return os.path.exists(self._p(name))

    def read(self, name) -> pd.DataFrame:
        return pd.read_parquet(self._p(name)) if self.exists(name) else pd.DataFrame()

    def write(self, name, df: pd.DataFrame, mode: str = "overwrite"):
        df = sanitize(df)
        if mode == "append" and self.exists(name):
            df = pd.concat([self.read(name), df], ignore_index=True)
        df.to_parquet(self._p(name), index=False)

    def write_all(self, tables: Dict[str, pd.DataFrame]):
        for k, v in tables.items():
            self.write(k, v)


class SparkStore:
    def __init__(self, spark, catalog: str, schema: str):
        # No Spark conf changes: serverless (Spark Connect) rejects them, and writes below build rows
        # with an explicit schema, so no Arrow setting is needed on any compute type.
        self.spark, self.catalog, self.schema = spark, catalog, schema

    def fq(self, name):
        return f"`{self.catalog}`.`{self.schema}`.`{name}`"

    def exists(self, name) -> bool:
        return self.spark.catalog.tableExists(f"{self.catalog}.{self.schema}.{name}")

    def read(self, name) -> pd.DataFrame:
        return self.spark.table(self.fq(name)).toPandas() if self.exists(name) else pd.DataFrame()

    @staticmethod
    def spark_schema(d: pd.DataFrame):
        """Explicit schema from pandas dtypes: no inference, so all-null or empty columns never fail."""
        from pyspark.sql import types as T
        fields = []
        for c in d.columns:
            s = d[c]
            if pd.api.types.is_bool_dtype(s):
                t = T.BooleanType()
            elif pd.api.types.is_integer_dtype(s):
                t = T.LongType()
            elif pd.api.types.is_float_dtype(s):
                t = T.DoubleType()
            elif pd.api.types.is_datetime64_any_dtype(s):
                t = T.TimestampType()
            else:
                t = T.StringType()
            fields.append(T.StructField(str(c), t, True))
        return T.StructType(fields)

    @staticmethod
    def _spark_ready(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        for c in d.columns:
            s = d[c]
            if pd.api.types.is_datetime64_any_dtype(s):
                if getattr(s.dt, "tz", None) is not None:
                    s = s.dt.tz_convert("UTC").dt.tz_localize(None)
                d[c] = pd.Series([v.to_pydatetime() if pd.notna(v) else None for v in s], index=d.index, dtype=object)
            elif pd.api.types.is_bool_dtype(s) or pd.api.types.is_integer_dtype(s):
                d[c] = s.astype(object).where(s.notna(), None)
            elif pd.api.types.is_float_dtype(s):
                d[c] = s.astype(float)
            else:
                d[c] = s.astype(object).where(s.notna(), None)
        return d

    def write(self, name, df: pd.DataFrame, mode: str = "overwrite"):
        d = sanitize(df)
        if d.shape[1] == 0:
            return
        schema = self.spark_schema(d)
        rows = [tuple(r) for r in self._spark_ready(d).itertuples(index=False, name=None)]
        sdf = self.spark.createDataFrame(rows, schema=schema)
        w = sdf.write.format("delta").mode(mode)
        w = w.option("overwriteSchema", "true") if mode == "overwrite" else w.option("mergeSchema", "true")
        w.saveAsTable(f"{self.catalog}.{self.schema}.{name}")

    def write_all(self, tables: Dict[str, pd.DataFrame], append: tuple = ()):
        for k, v in tables.items():
            self.write(k, v, "append" if k in append else "overwrite")


class SqlWarehouseStore:
    """Used by the Databricks App. Auth comes from the app's service principal
    (databricks.sdk Config reads DATABRICKS_HOST / CLIENT_ID / CLIENT_SECRET injected by Apps)."""

    def __init__(self, catalog: str, schema: str, warehouse_id: str):
        from databricks import sql
        from databricks.sdk.core import Config
        self.catalog, self.schema = catalog, schema
        cfg = Config()
        self.conn = sql.connect(server_hostname=cfg.host, http_path=f"/sql/1.0/warehouses/{warehouse_id}",
                                credentials_provider=lambda: cfg.authenticate)

    def fq(self, name):
        return f"`{self.catalog}`.`{self.schema}`.`{name}`"

    def exists(self, name) -> bool:
        with self.conn.cursor() as c:
            c.execute(f"SHOW TABLES IN `{self.catalog}`.`{self.schema}` LIKE '{name}'")
            return len(c.fetchall()) > 0   # errors (no catalog / no permission) propagate to the caller

    def read(self, name, where: str = "") -> pd.DataFrame:
        if not self.exists(name):
            return pd.DataFrame()
        with self.conn.cursor() as c:
            c.execute(f"SELECT * FROM {self.fq(name)} {where}")
            return c.fetchall_arrow().to_pandas()

    @staticmethod
    def _sqltype(s: pd.Series) -> str:
        if pd.api.types.is_bool_dtype(s):
            return "BOOLEAN"
        if pd.api.types.is_integer_dtype(s):
            return "BIGINT"
        if pd.api.types.is_float_dtype(s):
            return "DOUBLE"
        if pd.api.types.is_datetime64_any_dtype(s):
            return "TIMESTAMP"
        return "STRING"

    def append(self, name, df: pd.DataFrame, chunk: int = 200):
        """Append small result tables (app runs). Creates the table if needed."""
        d = sanitize(df)
        if not len(d):
            return
        cols = ", ".join(f"`{c}` {self._sqltype(d[c])}" for c in d.columns)
        with self.conn.cursor() as c:
            c.execute(f"CREATE TABLE IF NOT EXISTS {self.fq(name)} ({cols})")
            existing = [r[0] for r in c.execute(f"DESCRIBE TABLE {self.fq(name)}").fetchall()]
            d = d[[x for x in d.columns if x in existing]]
            collist = ", ".join(f"`{x}`" for x in d.columns)
            for start in range(0, len(d), chunk):
                part = d.iloc[start:start + chunk]
                params, rows = {}, []
                for i, rec in enumerate(part.itertuples(index=False)):
                    ph = []
                    for j, v in enumerate(rec):
                        k = f"p{i}_{j}"
                        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
                            params[k] = None
                        elif isinstance(v, (np.integer,)):
                            params[k] = int(v)
                        elif isinstance(v, (np.floating,)):
                            params[k] = float(v)
                        elif isinstance(v, (np.bool_,)):
                            params[k] = bool(v)
                        elif isinstance(v, pd.Timestamp):
                            params[k] = v.to_pydatetime()
                        else:
                            params[k] = v
                        ph.append(f":{k}")
                    rows.append("(" + ", ".join(ph) + ")")
                c.execute(f"INSERT INTO {self.fq(name)} ({collist}) VALUES " + ", ".join(rows), params)

    def write(self, name, df, mode="append"):
        self.append(name, df)


def store_from_env() -> object:
    """App backend selection: NIFTY_STORE=local uses NIFTY_LOCAL_DIR; otherwise SQL warehouse."""
    if os.environ.get("NIFTY_STORE", "sql").lower() == "local":
        return LocalStore(os.environ.get("NIFTY_LOCAL_DIR", "./local_tables"))
    return SqlWarehouseStore(os.environ.get("NIFTY_CATALOG", "main"), os.environ.get("NIFTY_SCHEMA", "nifty150"),
                             os.environ["DATABRICKS_WAREHOUSE_ID"])
