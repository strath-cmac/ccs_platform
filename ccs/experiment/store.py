"""Persistence layer for experiment metadata and results.

Source of truth is SQLite (atomic, queryable, resume-friendly). The summary
CSV is regenerated from SQLite after each experiment so humans can pandas
their way through it without learning the schema.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from .state import ExperimentStage

logger = logging.getLogger(__name__)


@dataclass
class ExperimentRecord:
    """One row of the experiments table."""

    experiment_id: str
    iteration: int
    run_name: str
    started_at: str
    # Inputs
    antisolvent_flowrate: float
    as_ratio: float
    solution_flowrate: float
    suggestion_source: str
    # Outputs / state
    stage: str = ExperimentStage.PROPOSED.value
    objective: Optional[float] = None
    summary_stats_json: Optional[str] = None
    image_dir: Optional[str] = None
    image_csv: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    extra_json: str = field(default_factory=lambda: "{}")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    iteration INTEGER NOT NULL,
    run_name TEXT NOT NULL,
    started_at TEXT NOT NULL,
    antisolvent_flowrate REAL NOT NULL,
    as_ratio REAL NOT NULL,
    solution_flowrate REAL NOT NULL,
    suggestion_source TEXT NOT NULL,
    stage TEXT NOT NULL,
    objective REAL,
    summary_stats_json TEXT,
    image_dir TEXT,
    image_csv TEXT,
    finished_at TEXT,
    error TEXT,
    extra_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_run_iter
    ON experiments (run_name, iteration);
"""


class ExperimentStore:
    def __init__(self, root_dir: Path, sqlite_filename: str, summary_csv: str):
        self._root = root_dir
        self._root.mkdir(parents=True, exist_ok=True)
        self._db_path = self._root / sqlite_filename
        self._summary_csv = self._root / summary_csv
        self._init_schema()

    def _init_schema(self) -> None:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()

    # -- writes --------------------------------------------------------------
    def new_record(
        self,
        iteration: int,
        run_name: str,
        antisolvent_flowrate: float,
        as_ratio: float,
        solution_flowrate: float,
        suggestion_source: str,
    ) -> ExperimentRecord:
        rec = ExperimentRecord(
            experiment_id=str(uuid.uuid4()),
            iteration=iteration,
            run_name=run_name,
            started_at=datetime.now(timezone.utc).isoformat(),
            antisolvent_flowrate=antisolvent_flowrate,
            as_ratio=as_ratio,
            solution_flowrate=solution_flowrate,
            suggestion_source=suggestion_source,
        )
        self._upsert(rec)
        return rec

    def update(self, rec: ExperimentRecord) -> None:
        self._upsert(rec)

    def _upsert(self, rec: ExperimentRecord) -> None:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, iteration, run_name, started_at,
                    antisolvent_flowrate, as_ratio, solution_flowrate,
                    suggestion_source, stage, objective, summary_stats_json,
                    image_dir, image_csv, finished_at, error, extra_json
                ) VALUES (
                    :experiment_id, :iteration, :run_name, :started_at,
                    :antisolvent_flowrate, :as_ratio, :solution_flowrate,
                    :suggestion_source, :stage, :objective, :summary_stats_json,
                    :image_dir, :image_csv, :finished_at, :error, :extra_json
                )
                ON CONFLICT(experiment_id) DO UPDATE SET
                    stage=excluded.stage,
                    objective=excluded.objective,
                    summary_stats_json=excluded.summary_stats_json,
                    image_dir=excluded.image_dir,
                    image_csv=excluded.image_csv,
                    finished_at=excluded.finished_at,
                    error=excluded.error,
                    extra_json=excluded.extra_json
                """,
                rec.__dict__,
            )
            conn.commit()
        self._refresh_summary_csv()

    def _refresh_summary_csv(self) -> None:
        df = self.read_all()
        df.to_csv(self._summary_csv, index=False)

    # -- reads ---------------------------------------------------------------
    def read_all(self) -> pd.DataFrame:
        with closing(sqlite3.connect(self._db_path)) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM experiments ORDER BY iteration ASC", conn
            )
        return df

    def last_completed_iteration(self, run_name: str) -> int:
        """Return the highest iteration number that reached ``done`` stage."""
        with closing(sqlite3.connect(self._db_path)) as conn:
            row = conn.execute(
                """
                SELECT MAX(iteration) FROM experiments
                WHERE run_name = ? AND stage = ?
                """,
                (run_name, ExperimentStage.DONE.value),
            ).fetchone()
        return int(row[0]) if row and row[0] is not None else -1

    def load_history_for_bo(self, run_name: str) -> pd.DataFrame:
        """Rows usable for warm-starting BO within the same run."""
        with closing(sqlite3.connect(self._db_path)) as conn:
            df = pd.read_sql_query(
                """
                SELECT antisolvent_flowrate, as_ratio, objective
                FROM experiments
                WHERE run_name = ?
                  AND stage = ?
                  AND objective IS NOT NULL
                """,
                conn,
                params=(run_name, ExperimentStage.DONE.value),
            )
        return df

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def encode_stats(stats: dict) -> str:
        return json.dumps(stats, default=float)
