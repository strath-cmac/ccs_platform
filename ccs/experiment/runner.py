"""Experiment orchestrator: ties together pumps, camera, inference, BO.

Responsibilities are kept narrow:
  * Decide what's next (delegated to BayesOptimizer).
  * Drive hardware through the named workflow stages.
  * Persist everything we touched.
  * Guarantee safe shutdown via a single top-level try/finally.

This module is the only place that knows the *order* of stages. Stage
durations and pump choices come from config.
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from pathlib import Path
from typing import Optional

import pandas as pd

from ..config import AppConfig
from ..hardware.camera import BaslerCamera, CameraProtocol
from ..hardware.pump_client import PumpClient
from ..analysis.inference_client import InferenceClient
from ..optimization.bo import BayesOptimizer, Suggestion
from ..optimization.objective import get_objective, summary_stats
from .state import ExperimentStage
from .store import ExperimentRecord, ExperimentStore

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Top-level orchestrator. Use as a context manager."""

    def __init__(
        self,
        cfg: AppConfig,
        pump: PumpClient,
        camera: CameraProtocol,
        inference: InferenceClient,
        optimizer: BayesOptimizer,
        store: ExperimentStore,
        images_root: Path,
        per_image_csv_root: Path,
    ):
        self._cfg = cfg
        self._pump = pump
        self._camera = camera
        self._inference = inference
        self._optimizer = optimizer
        self._store = store
        self._images_root = images_root
        self._per_image_csv_root = per_image_csv_root
        self._objective_fn = get_objective(cfg.optimizer.objective_name)
        self._closed = False

    # -- lifecycle -----------------------------------------------------------
    def __enter__(self) -> "ExperimentRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown()

    def shutdown(self) -> None:
        """Best-effort cleanup. Always stops pumps, closes camera and clients."""
        if self._closed:
            return
        logger.info("Shutdown: stopping all pumps")
        try:
            self._pump.stop_all(
                pumps=self._cfg.run.active_pumps,
                pump4_channels=self._cfg.run.active_pump4_channels,
            )
        except Exception:
            logger.exception("Shutdown: stop_all failed")
        for closeable in (self._camera, self._inference, self._pump):
            try:
                closeable.close()
            except Exception:
                logger.exception("Shutdown: close failed for %r", closeable)
        self._closed = True

    # -- public entry point --------------------------------------------------
    def run(self, start_iteration: int = 0) -> None:
        """Run experiments until target count or fatal error.

        ``start_iteration`` is 0-based; pass the resumed iteration to skip
        completed ones (the caller looks this up via the store).
        """
        n_target = self._cfg.run.n_experiments
        for i in range(start_iteration, n_target):
            logger.info("=" * 70)
            logger.info("Iteration %d / %d", i + 1, n_target)
            logger.info("=" * 70)
            try:
                self._run_one_iteration(i)
            except KeyboardInterrupt:
                logger.warning("KeyboardInterrupt: aborting run")
                raise
            except Exception:
                logger.exception(
                    "Iteration %d failed; will stop pumps and continue", i
                )
                # Pumps are stopped inside _run_one_iteration's finally; here
                # we make sure nothing is still running before the next iter.
                self._pump.stop_all()
                # We continue rather than abort the whole run; flip this if
                # you'd rather halt on first failure.
                continue

    # -- one iteration -------------------------------------------------------
    def _run_one_iteration(self, iteration: int) -> None:
        suggestion = self._optimizer.suggest()
        self._validate_suggestion(suggestion)

        rec = self._store.new_record(
            iteration=iteration,
            run_name=self._cfg.run.run_name,
            antisolvent_flowrate=suggestion.antisolvent_flowrate,
            as_ratio=suggestion.as_ratio,
            solution_flowrate=suggestion.solution_flowrate,
            suggestion_source=suggestion.source,
        )
        logger.info(
            "Proposed (source=%s): Q_as=%.3f mL/min  AS_ratio=%.3f  Q_sol=%.3f mL/min",
            suggestion.source,
            suggestion.antisolvent_flowrate,
            suggestion.as_ratio,
            suggestion.solution_flowrate,
        )

        # Tell the mock inference about the conditions (real inference ignores)
        set_inputs = getattr(self._inference, "set_inputs", None)
        if callable(set_inputs):
            set_inputs(suggestion.antisolvent_flowrate, suggestion.as_ratio)

        try:
            # 1. Set flow rates on solution + antisolvent pumps
            self._set_stage(rec, ExperimentStage.PUMPS_SET)
            self._pump.set_flow_rate(
                self._cfg.run.solution_pump_number, suggestion.solution_flowrate
            )
            self._pump.set_flow_rate(
                self._cfg.run.antisolvent_pump_number,
                suggestion.antisolvent_flowrate,
            )

            # 2. Start pumps
            self._set_stage(rec, ExperimentStage.PUMPS_STARTED)
            self._pump.start_pump(self._cfg.run.solution_pump_number)
            self._pump.start_pump(self._cfg.run.antisolvent_pump_number)

            # 3. Steady-state / fill wait
            self._set_stage(rec, ExperimentStage.STEADY_STATE)
            self._sleep_with_log(
                self._cfg.timing.fill_and_steady_state_s, "fill & steady-state"
            )

            # 4. High-RPM flush via pump4
            self._set_stage(rec, ExperimentStage.FLUSHING)
            self._pump.set_pump4_rpm(
                self._cfg.pump4.channel,
                self._cfg.pump4.flush_rpm,
            )
            self._pump.start_pump4(self._cfg.pump4.channel)
            self._sleep_with_log(
                self._cfg.timing.flush_high_rpm_duration_s, "high-rpm flush"
            )

            # 5. Drop to imaging flow
            #    (this is the operation that returned 503 in your test - the
            #    retry layer handles it.)
            self._pump.set_pump4_rpm(
                self._cfg.pump4.channel,
                self._cfg.pump4.imaging_rpm,
            )
            self._sleep_with_log(
                self._cfg.timing.imaging_flow_settle_s, "imaging-flow settle"
            )

            # 6. Image capture
            self._set_stage(rec, ExperimentStage.IMAGING)
            label = f"exp_{iteration:04d}_Qas{suggestion.antisolvent_flowrate:.3f}_AS{suggestion.as_ratio:.3f}"
            image_dir = self._camera.capture(self._images_root, label)
            rec.image_dir = str(image_dir)

            # 7. Stop the feed pumps; pump4 will be stopped during cleaning
            self._pump.stop_pump(self._cfg.run.solution_pump_number)
            self._pump.stop_pump(self._cfg.run.antisolvent_pump_number)

            # 8. Analysis
            self._set_stage(rec, ExperimentStage.ANALYZING)
            features = self._inference.predict_directory(image_dir)
            # Persist per-image CSV
            csv_path = self._per_image_csv_root / f"{label}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            features.to_csv(csv_path, index=False)
            rec.image_csv = str(csv_path)

            # 9. Objective
            objective_value = float(self._objective_fn(features))
            stats = summary_stats(features)
            rec.objective = objective_value
            rec.summary_stats_json = ExperimentStore.encode_stats(stats)
            logger.info(
                "Objective: %.4f  (n_particles=%d)",
                objective_value,
                stats.get("n_particles", 0),
            )

            # Feed the result back into BO
            self._optimizer.add_observation(
                suggestion.antisolvent_flowrate,
                suggestion.as_ratio,
                objective_value,
            )

            # 10. Cleaning sequence (pump4 stays on at imaging rpm for cleaning,
            #     then stops). Real chemistry teams may want to swap this for a
            #     dedicated solvent flush; expose more config if so.
            self._set_stage(rec, ExperimentStage.CLEANING)
            self._sleep_with_log(
                self._cfg.timing.cleaning_duration_s, "cleaning"
            )
            self._pump.stop_pump4(self._cfg.pump4.channel)

            # 11. Done
            rec.stage = ExperimentStage.DONE.value
            rec.finished_at = _now_iso()
            self._store.update(rec)
            logger.info("Iteration %d complete.", iteration)

        except Exception as e:
            # On any failure, mark the record and stop the feed pumps fast.
            logger.exception("Iteration %d raised", iteration)
            rec.stage = ExperimentStage.FAILED.value
            rec.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            rec.finished_at = _now_iso()
            self._store.update(rec)
            # Stop everything we may have started; safe to call repeatedly.
            self._pump.stop_all(
                pumps=self._cfg.run.active_pumps,
                pump4_channels=self._cfg.run.active_pump4_channels,
            )
            raise

    # -- helpers -------------------------------------------------------------
    def _validate_suggestion(self, s: Suggestion) -> None:
        b = self._cfg.safety
        if not (b.antisolvent_flowrate_min <= s.antisolvent_flowrate <= b.antisolvent_flowrate_max):
            raise ValueError(
                f"Suggested Q_as {s.antisolvent_flowrate} outside bounds"
            )
        if not (b.as_ratio_min <= s.as_ratio <= b.as_ratio_max):
            raise ValueError(f"Suggested AS_ratio {s.as_ratio} outside bounds")
        if not (b.solution_flowrate_min <= s.solution_flowrate <= b.solution_flowrate_max):
            raise ValueError(
                f"Derived Q_sol {s.solution_flowrate} outside bounds"
            )

    def _set_stage(self, rec: ExperimentRecord, stage: ExperimentStage) -> None:
        rec.stage = stage.value
        self._store.update(rec)
        logger.info("Stage: %s", stage.value)

    @staticmethod
    def _sleep_with_log(duration_s: float, label: str) -> None:
        logger.info("Sleeping %.1fs for %s", duration_s, label)
        # Sleep in small chunks so KeyboardInterrupt is responsive.
        end = time.monotonic() + duration_s
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(1.0, remaining))


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
