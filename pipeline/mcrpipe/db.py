"""Postgres access: plain SQL through psycopg, one short connection per unit of
work (a shard delivery, a coordinator step)."""

import json
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from .config import Config

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"
BACKTEST_SCHEMA = SCHEMA.with_name("backtest.sql")


def connect(cfg: Config) -> psycopg.Connection:
    return psycopg.connect(cfg.database_url, row_factory=dict_row)


def event(conn: psycopg.Connection, run_id: str, idx: int, round_: int, attempt: int, kind: str,
          worker: str | None, detail: str | None = None) -> None:
    conn.execute(
        "insert into shard_events (run_id, idx, round, attempt, kind, worker, detail)"
        " values (%s, %s, %s, %s, %s, %s, %s)",
        (run_id, idx, round_, attempt, kind, worker, detail))


def apply_schema(cfg: Config) -> bool:
    """Creates the tables unless they exist; returns whether it made the run
    tables. The backtest tables are added to an older database too."""
    with connect(cfg) as conn:
        exists = conn.execute("select to_regclass('public.runs') is not null as e").fetchone()["e"]
        if not exists:
            conn.execute(SCHEMA.read_text())
        # Added after the first release of the schema; null means not checked.
        conn.execute("alter table reports add column if not exists verified boolean")
        conn.execute(BACKTEST_SCHEMA.read_text())
        return not exists


def jsonb(value: object) -> str:
    return json.dumps(value)
