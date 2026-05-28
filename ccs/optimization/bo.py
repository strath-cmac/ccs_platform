"""Bayesian optimization over AS_ratio only.

Q_as (antisolvent flow rate) is held fixed by the experimenter; the only
free variable is AS_ratio, from which Q_sol is derived as Q_sol = Q_as / AS_ratio.

This single-variable formulation avoids the NaN normalization bug that occurred
when antisolvent_flowrate_min == antisolvent_flowrate_max, and is the correct
model for this experimental setup.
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

# Column names used in BO history and warm-start CSVs.
INPUT_COLUMNS = ["as_ratio"]
OUTPUT_COLUMN = "objective"


@dataclass(frozen=True)
class Suggestion:
    """A single proposed experiment condition."""

    antisolvent_flowrate: float   # fixed value, passed through for logging
    as_ratio: float               # the optimized variable
    solution_flowrate: float      # derived: Q_as / AS_ratio
    source: str                   # "sobol" | "bo"


class BayesOptimizer:
    """Single-variable BoTorch optimizer over AS_ratio."""

    def __init__(
        self,
        cfg: OptimizerConfig,
        bounds: SafetyBoundsConfig,
        fixed_q_as: float,
        device: str = "cpu",
    ):
        self._cfg = cfg
        self._bounds = bounds
        self._fixed_q_as = fixed_q_as
        self._device = torch.device(device)
        self._dtype = torch.double

        # 1-D bounds over AS_ratio
        self._lb = np.array([bounds.as_ratio_min], dtype=float)
        self._ub = np.array([bounds.as_ratio_max], dtype=float)

        # History in physical units
        self._X: list[np.ndarray] = []   # shape (n, 1) — just as_ratio
        self._y: list[float] = []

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
        # 1-D Sobol over [0, 1]
        bounds_t = torch.stack(
            [torch.zeros(1, dtype=self._dtype), torch.ones(1, dtype=self._dtype)]
        )
        samples = draw_sobol_samples(bounds=bounds_t, n=n, q=1, seed=seed)
        samples = samples.squeeze(1).cpu().numpy()   # (n, 1)
        return [self._denormalize(s) for s in samples]

    # -- history ingestion ---------------------------------------------------
    def add_observation(self, as_ratio: float, objective_value: float) -> None:
        if not np.isfinite(as_ratio):
            logger.warning("Skipping observation with non-finite as_ratio=%s", as_ratio)
            return
        if not np.isfinite(objective_value):
            logger.warning(
                "Skipping non-finite objective (as_ratio=%.3f, obj=%s)",
                as_ratio, objective_value,
            )
            return
        self._X.append(np.array([as_ratio], dtype=float))
        self._y.append(float(objective_value))

    def warm_start_from_csv(self, csv_path: Path) -> int:
        """Load historical (as_ratio, objective) rows. Returns count added."""
        if not csv_path.exists():
            logger.warning("Warm-start CSV %s does not exist; skipping", csv_path)
            return 0
        df = pd.read_csv(csv_path)
        required = {INPUT_COLUMNS[0], OUTPUT_COLUMN}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Warm-start CSV {csv_path} missing columns: {sorted(missing)}"
            )
        n_added = 0
        for _, row in df.iterrows():
            as_r = float(row["as_ratio"])
            obj = float(row["objective"])
            if not (self._bounds.as_ratio_min <= as_r <= self._bounds.as_ratio_max):
                logger.warning(
                    "Warm-start row out of bounds (AS_ratio=%.3f); skipping", as_r
                )
                continue
            self.add_observation(as_r, obj)
            n_added += 1
        self.maybe_skip_sobol()
        logger.info("Warm-start: added %d observations from %s", n_added, csv_path)
        return n_added

    def maybe_skip_sobol(self) -> None:
        """Drain Sobol queue if we already have enough observations."""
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

        # 2) Not enough data yet — random fallback
        if self.n_observations() < self._cfg.min_points_for_gp:
            rng = np.random.default_rng(self._cfg.seed + self.n_observations())
            x_unit = rng.random(1)
            x_phys = self._denormalize(x_unit)
            return self._build_suggestion(x_phys, source="sobol")

        # 3) Fit GP + optimize acquisition
        try:
            x_phys = self._bo_step()
            return self._build_suggestion(x_phys, source="bo")
        except Exception:
            logger.exception("BO step failed; falling back to random suggestion")
            rng = np.random.default_rng(self._cfg.seed + self.n_observations() + 1)
            x_unit = rng.random(1)
            x_phys = self._denormalize(x_unit)
            return self._build_suggestion(x_phys, source="sobol")

    def _build_suggestion(self, x_phys: np.ndarray, source: str) -> Suggestion:
        as_r = float(np.clip(x_phys[0], self._lb[0], self._ub[0]))
        q_as = self._fixed_q_as
        q_sol = q_as / as_r

        # Nudge AS_ratio if derived Q_sol violates bounds
        if q_sol < self._bounds.solution_flowrate_min:
            as_r = min(q_as / self._bounds.solution_flowrate_min, self._bounds.as_ratio_max)
            q_sol = q_as / as_r
            logger.warning("Nudged AS_ratio to %.3f (Q_sol floor)", as_r)
        if q_sol > self._bounds.solution_flowrate_max:
            as_r = max(q_as / self._bounds.solution_flowrate_max, self._bounds.as_ratio_min)
            q_sol = q_as / as_r
            logger.warning("Nudged AS_ratio to %.3f (Q_sol ceiling)", as_r)

        return Suggestion(
            antisolvent_flowrate=q_as,
            as_ratio=as_r,
            solution_flowrate=q_sol,
            source=source,
        )

    # -- GP fit + acquisition ------------------------------------------------
    def _bo_step(self) -> np.ndarray:
        X = np.vstack(self._X)           # (n, 1)
        y = np.asarray(self._y, dtype=float)
        X_unit = self._normalize(X)      # (n, 1) in [0, 1]

        # Standardize outputs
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

        unit_bounds = torch.stack([
            torch.zeros(1, dtype=self._dtype, device=self._device),
            torch.ones(1, dtype=self._dtype, device=self._device),
        ])
        candidate, _ = optimize_acqf(
            acq_function=acq,
            bounds=unit_bounds,
            q=1,
            num_restarts=self._cfg.num_restarts,
            raw_samples=self._cfg.raw_samples,
        )
        x_unit = candidate.detach().cpu().numpy().reshape(-1)   # (1,)
        return self._denormalize(x_unit)

    # -- introspection -------------------------------------------------------
    def history_dataframe(self) -> pd.DataFrame:
        if not self._X:
            return pd.DataFrame(columns=["antisolvent_flowrate"] + INPUT_COLUMNS + [OUTPUT_COLUMN])
        X = np.vstack(self._X)
        return pd.DataFrame({
            "antisolvent_flowrate": self._fixed_q_as,
            "as_ratio": X[:, 0],
            "objective": self._y,
        })
