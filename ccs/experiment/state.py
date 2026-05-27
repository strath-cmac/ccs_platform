"""Experiment state machine.

Stages are linear (no branching), so we model them as an ordered enum.
Persisting the current stage in SQLite lets us answer ``did experiment N
finish?`` for resume support.
"""
from __future__ import annotations

from enum import Enum


class ExperimentStage(str, Enum):
    PROPOSED = "proposed"
    PUMPS_SET = "pumps_set"
    PUMPS_STARTED = "pumps_started"
    STEADY_STATE = "steady_state"
    FLUSHING = "flushing"
    IMAGING = "imaging"
    ANALYZING = "analyzing"
    CLEANING = "cleaning"
    DONE = "done"
    FAILED = "failed"

    def is_terminal(self) -> bool:
        return self in (ExperimentStage.DONE, ExperimentStage.FAILED)
