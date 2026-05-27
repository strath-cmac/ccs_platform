"""Pluggable objective functions for Bayesian optimization.

Each objective takes a per-particle DataFrame (output of the inference
server) and returns a single scalar score. **By convention the score is
something the optimizer should maximize.** Each objective is responsible
for its own sign conventions.

To add a new objective, decorate a function with ``@register_objective``.
"""
from __future__ import annotations

import logging
import math
from typing import Callable, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ObjectiveFn = Callable[[pd.DataFrame], float]
_REGISTRY: Dict[str, ObjectiveFn] = {}


def register_objective(name: str) -> Callable[[ObjectiveFn], ObjectiveFn]:
    def deco(fn: ObjectiveFn) -> ObjectiveFn:
        if name in _REGISTRY:
            raise ValueError(f"Objective {name!r} already registered")
        _REGISTRY[name] = fn
        return fn

    return deco


def get_objective(name: str) -> ObjectiveFn:
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown objective {name!r}. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_percentile(arr: np.ndarray, q: float) -> float:
    if len(arr) == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def _psd_span(diameters: np.ndarray) -> float:
    """(D90 - D10) / D50, the standard PSD span metric."""
    if len(diameters) < 5:
        return float("nan")
    d10 = _safe_percentile(diameters, 10)
    d50 = _safe_percentile(diameters, 50)
    d90 = _safe_percentile(diameters, 90)
    if d50 <= 0:
        return float("nan")
    return (d90 - d10) / d50


# ---------------------------------------------------------------------------
# Built-in objectives
# ---------------------------------------------------------------------------


@register_objective("narrow_psd_low_aspect")
def narrow_psd_low_aspect(df: pd.DataFrame) -> float:
    """Reward narrow particle-size distributions with near-equant crystals.

    Score (higher is better):
        score = - PSD_span - lambda * mean(aspect_ratio - 1)
    where aspect_ratio = length / width (clipped to >= 1).

    Returns NaN if too few particles to estimate PSD.
    """
    if df.empty:
        return float("nan")

    # Use ce_diameter as the size descriptor; fall back to sqrt(area) if absent
    if "ce_diameter" in df.columns:
        diameters = df["ce_diameter"].to_numpy(dtype=float)
    elif "area" in df.columns:
        diameters = np.sqrt(df["area"].to_numpy(dtype=float))
    else:
        return float("nan")

    diameters = diameters[np.isfinite(diameters) & (diameters > 0)]
    span = _psd_span(diameters)
    if not math.isfinite(span):
        return float("nan")

    if {"length", "width"}.issubset(df.columns):
        length = df["length"].to_numpy(dtype=float)
        width = df["width"].to_numpy(dtype=float)
        valid = np.isfinite(length) & np.isfinite(width) & (width > 0)
        aspect = np.divide(length[valid], width[valid])
        aspect = np.clip(aspect, 1.0, None)
        aspect_penalty = float(np.mean(aspect - 1.0)) if aspect.size else 0.0
    else:
        aspect_penalty = 0.0

    lam = 0.5
    score = -(span + lam * aspect_penalty)
    logger.debug(
        "objective narrow_psd_low_aspect: n=%d span=%.3f aspect_pen=%.3f score=%.3f",
        len(diameters),
        span,
        aspect_penalty,
        score,
    )
    return score


@register_objective("max_yield_proxy")
def max_yield_proxy(df: pd.DataFrame) -> float:
    """Reward more, larger particles (proxy for yield).

    Score = log(1 + total_area). Useful as a sanity-check objective.
    """
    if df.empty or "area" not in df.columns:
        return float("nan")
    total_area = float(df["area"].sum())
    return math.log1p(max(total_area, 0.0))


def summary_stats(df: pd.DataFrame) -> dict:
    """Compute compact summary stats stored per-experiment for inspection."""
    if df.empty:
        return {"n_particles": 0}
    stats: dict = {"n_particles": int(len(df))}
    if "ce_diameter" in df.columns:
        d = df["ce_diameter"].to_numpy(dtype=float)
        d = d[np.isfinite(d) & (d > 0)]
        if d.size:
            stats.update(
                {
                    "ce_d10": _safe_percentile(d, 10),
                    "ce_d50": _safe_percentile(d, 50),
                    "ce_d90": _safe_percentile(d, 90),
                    "ce_mean": float(np.mean(d)),
                    "psd_span": _psd_span(d),
                }
            )
    if {"length", "width"}.issubset(df.columns):
        length = df["length"].to_numpy(dtype=float)
        width = df["width"].to_numpy(dtype=float)
        valid = np.isfinite(length) & np.isfinite(width) & (width > 0)
        if valid.any():
            stats["aspect_mean"] = float(np.mean(length[valid] / width[valid]))
    return stats
