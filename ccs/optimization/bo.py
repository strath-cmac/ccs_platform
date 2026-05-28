"""Bayesian optimization over (antisolvent_flowrate, AS_ratio).

Design choices (see top-level architecture notes):
  * Decision variables: antisolvent flow rate Q_as (mL/min) and AS_ratio.
    The solution flow rate is derived as Q_sol = Q_as / AS_ratio.
  * Internally inputs are normalized to [0, 1]; outputs are standardized.
  * For the first ``n_initial_sobol`` experiments we use a Sobol seed design.
  * Once we have at least ``min_points_for_gp`` finite observations, we fit
    a SingleTaskGP and use the configured acquisition function.
  * Warm-starting from a historical CSV is supported.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from botorch.acquisition import (
    LogExpectedImprovement,
    ProbabilityOfImprovement,
    UpperConfidenceBound,
)
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from ..config import OptimizerConfig, SafetyBoundsConfig

logger = logging.getLogger(__name__)


# Column names used in BO history (matches what we persist to disk).
INPUT_COLUMNS = ["antisolvent_flowrate", "as_ratio"]
OUTPUT_COLUMN = "objective"


@dataclass(frozen=True)
class Suggestion:
    """A single proposed experiment condition."""

    antisolvent_flowrate: float
    as_ratio: float
    # Derived: solution flow rate (mL/min)
    solution_flowrate: float
    source: str  # "sobol" | "bo" | "warm_start"


class BayesOptimizer:
    """BoTorch-backed optimizer over (Q_as, AS_ratio)."""

    def __init__(
        self,
        cfg: OptimizerConfig,
        bounds: SafetyBoundsConfig,
        device: str = "cpu",
    ):
        self._cfg = cfg
        self._bounds = bounds
        self._device = torch.device(device)
        self._dtype = torch.double

        # Physical bounds (mL/min, dimensionless)
        self._lb = np.array(
            [bounds.antisolvent_flowrate_min, bounds.as_ratio_min], dtype=float
        )
        self._ub = np.array(
            [bounds.antisolvent_flowrate_max, bounds.as_ratio_max], dtype=float
        )

        # History stored in physical units; we normalize on the fly for the GP.
        self._X: list[np.ndarray] = []
        self._y: list[float] = []

        # Pre-compute Sobol seed in physical units (reproducible).
        self._sobol_queue = self._make_sobol_queue(cfg.n_initial_sobol, cfg.seed)

    # -- normalization -------------------------------------------------------
    def _normalize(self, X: np.ndarray) -> np.ndarray:
        return (X - self._lb) / (self._ub - self._lb)

    def _denormalize(self, X_unit: np.ndarray) -> np.ndarray:
        return self._lb + X_unit * (self._ub - self._lb)

    # -- seed design ---------------------------------------------------------
    def _make_sobol_queue(self, n: int, seed: int) -> list[np.ndarray]:
        if n <= 0:
            return []
        bounds_t = torch.stack(
            [torch.zeros(2, dtype=self._dtype), torch.ones(2, dtype=self._dtype)]
        )
        samples = draw_sobol_samples(bounds=bounds_t, n=n, q=1, seed=seed)
        samples = samples.squeeze(1).cpu().numpy()
        return [self._denormalize(s) for s in samples]

    # -- history ingestion ---------------------------------------------------
    def add_observation(
        self,
        antisolvent_flowrate: float,
        as_ratio: float,
        objective_value: float,
    ) -> None:
        if not np.isfinite(objective_value):
            logger.warning(
                "Skipping non-finite observation (Q_as=%.3f, AS=%.3f, obj=%s)",
                antisolvent_flowrate,
                as_ratio,
                objective_value,
            )
            return
        if not (np.isfinite(antisolvent_flowrate) and np.isfinite(as_ratio)):
            logger.warning(
                "Skipping observation with non-finite inputs "
                "(Q_as=%s, AS=%s)", antisolvent_flowrate, as_ratio,
            )
            return
        self._X.append(np.array([antisolvent_flowrate, as_ratio], dtype=float))
        self._y.append(float(objective_value))

    def warm_start_from_csv(self, csv_path: Path) -> int:
        """Load historical (Q_as, AS_ratio, objective) rows. Returns count."""
        if not csv_path.exists():
            logger.warning("Warm-start CSV %s does not exist; skipping", csv_path)
            return 0
        df = pd.read_csv(csv_path)
        required = set(INPUT_COLUMNS + [OUTPUT_COLUMN])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Warm-start CSV {csv_path} missing columns: {sorted(missing)}"
            )
        n_added = 0
        for _, row in df.iterrows():
            q_as = float(row["antisolvent_flowrate"])
            as_r = float(row["as_ratio"])
            obj = float(row["objective"])
            if not (
                self._bounds.antisolvent_flowrate_min
                <= q_as
                <= self._bounds.antisolvent_flowrate_max
                and self._bounds.as_ratio_min <= as_r <= self._bounds.as_ratio_max
            ):
                logger.warning(
                    "Warm-start row out of bounds (Q_as=%.3f, AS=%.3f); skipping",
                    q_as,
                    as_r,
                )
                continue
            self.add_observation(q_as, as_r, obj)
            n_added += 1

        self.maybe_skip_sobol()
        logger.info("Warm-start: added %d observations from %s", n_added, csv_path)
        return n_added

    def maybe_skip_sobol(self) -> None:
        """Drain the Sobol seed queue if we already have enough observations.

        Call this after bulk-loading historical observations (resume or warm
        start). Without it, resume would re-propose the same Sobol points the
        original run already executed.
        """
        if self.n_observations() >= self._cfg.n_initial_sobol:
            if self._sobol_queue:
                logger.info(
                    "Skipping %d remaining Sobol seed points "
                    "(have %d observations already)",
                    len(self._sobol_queue),
                    self.n_observations(),
                )
            self._sobol_queue.clear()

    # -- core: suggest next --------------------------------------------------
    def n_observations(self) -> int:
        return len(self._y)

    def suggest(self) -> Suggestion:
        # 1) Drain Sobol seed first
        if self._sobol_queue:
            x_phys = self._sobol_queue.pop(0)
            return self._build_suggestion(x_phys, source="sobol")

        # 2) If not enough data for GP yet, fall back to random uniform
        if self.n_observations() < self._cfg.min_points_for_gp:
            rng = np.random.default_rng(self._cfg.seed + self.n_observations())
            x_unit = rng.random(2)
            x_phys = self._denormalize(x_unit)
            return self._build_suggestion(x_phys, source="sobol")

        # 3) Fit GP + optimize acquisition
        try:
            x_phys = self._bo_step()
            return self._build_suggestion(x_phys, source="bo")
        except Exception:
            logger.exception("BO step failed; falling back to random suggestion")
            rng = np.random.default_rng(self._cfg.seed + self.n_observations() + 1)
            x_unit = rng.random(2)
            x_phys = self._denormalize(x_unit)
            return self._build_suggestion(x_phys, source="sobol")

    def _build_suggestion(self, x_phys: np.ndarray, source: str) -> Suggestion:
        q_as = float(np.clip(x_phys[0], self._lb[0], self._ub[0]))
        as_r = float(np.clip(x_phys[1], self._lb[1], self._ub[1]))
        q_sol = q_as / as_r
        # Apply solution-flow safety bounds. If violated, nudge AS_ratio.
        if q_sol < self._bounds.solution_flowrate_min:
            as_r = q_as / self._bounds.solution_flowrate_min
            as_r = float(np.clip(as_r, self._bounds.as_ratio_min, self._bounds.as_ratio_max))
            q_sol = q_as / as_r
            logger.warning(
                "Suggestion violated min solution flow rate; nudged AS_ratio to %.3f",
                as_r,
            )
        if q_sol > self._bounds.solution_flowrate_max:
            as_r = q_as / self._bounds.solution_flowrate_max
            as_r = float(np.clip(as_r, self._bounds.as_ratio_min, self._bounds.as_ratio_max))
            q_sol = q_as / as_r
            logger.warning(
                "Suggestion violated max solution flow rate; nudged AS_ratio to %.3f",
                as_r,
            )
        return Suggestion(
            antisolvent_flowrate=q_as,
            as_ratio=as_r,
            solution_flowrate=q_sol,
            source=source,
        )

    # -- GP fit + acquisition ------------------------------------------------
    def _bo_step(self) -> np.ndarray:
        X = np.vstack(self._X)
        y = np.asarray(self._y, dtype=float)
        X_unit = self._normalize(X)

        # Standardize outputs for numerical stability
        y_mean = float(np.mean(y))
        y_std = float(np.std(y)) or 1.0
        y_std_arr = (y - y_mean) / y_std

        X_t = torch.tensor(X_unit, dtype=self._dtype, device=self._device)
        y_t = torch.tensor(
            y_std_arr.reshape(-1, 1), dtype=self._dtype, device=self._device
        )

        model = SingleTaskGP(train_X=X_t, train_Y=y_t)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)

        best_f = float(y_t.max().item())
        if self._cfg.acquisition == "logei":
            acq = LogExpectedImprovement(model=model, best_f=best_f)
        elif self._cfg.acquisition == "ucb":
            acq = UpperConfidenceBound(model=model, beta=self._cfg.ucb_beta)
        elif self._cfg.acquisition == "pi":
            acq = ProbabilityOfImprovement(model=model, best_f=best_f)
        else:
            raise ValueError(f"Unknown acquisition: {self._cfg.acquisition}")

        unit_bounds = torch.stack(
            [
                torch.zeros(2, dtype=self._dtype, device=self._device),
                torch.ones(2, dtype=self._dtype, device=self._device),
            ]
        )
        candidate, _ = optimize_acqf(
            acq_function=acq,
            bounds=unit_bounds,
            q=1,
            num_restarts=self._cfg.num_restarts,
            raw_samples=self._cfg.raw_samples,
        )
        x_unit = candidate.detach().cpu().numpy().reshape(-1)
        return self._denormalize(x_unit)

    # -- introspection -------------------------------------------------------
    def history_dataframe(self) -> pd.DataFrame:
        if not self._X:
            return pd.DataFrame(columns=INPUT_COLUMNS + [OUTPUT_COLUMN])
        X = np.vstack(self._X)
        return pd.DataFrame(
            {
                "antisolvent_flowrate": X[:, 0],
                "as_ratio": X[:, 1],
                "objective": self._y,
            }
        )
