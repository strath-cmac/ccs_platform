"""Mock hardware implementations for dry-run mode.

These let you exercise the full orchestrator (BO loop, persistence, logging)
without any real hardware. The image generator produces simple synthetic
particle data so the objective function returns something meaningful.
"""
from __future__ import annotations

import logging
import time
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MockPumpClient:
    """In-memory pump that records every command but does nothing physical."""

    def __init__(self) -> None:
        self.flow_rates: dict[int, float] = {}
        self.rpms: dict[int, float] = {}
        self.running: set[tuple[str, int]] = set()
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        self._closed = True

    def health(self):
        return {"status": "ok"}

    def set_flow_rate(self, pump: int, flow_rate: float) -> None:
        logger.info("[dry-run] pump%d set_flow_rate=%.3f", pump, flow_rate)
        self.flow_rates[pump] = flow_rate

    def start_pump(self, pump: int) -> None:
        logger.info("[dry-run] pump%d start", pump)
        self.running.add(("pump", pump))

    def stop_pump(self, pump: int) -> None:
        logger.info("[dry-run] pump%d stop", pump)
        self.running.discard(("pump", pump))

    def pump_status(self, pump: int) -> Any:
        return {
            "running": ("pump", pump) in self.running,
            "flow_rate": self.flow_rates.get(pump, 0.0),
        }

    def set_pump4_rpm(self, channel: int, rpm: float, verify: bool = True) -> None:
        logger.info("[dry-run] pump4.ch%d rpm=%.2f", channel, rpm)
        self.rpms[channel] = rpm

    def start_pump4(self, channel: int) -> None:
        logger.info("[dry-run] pump4.ch%d start", channel)
        self.running.add(("pump4", channel))

    def stop_pump4(self, channel: int) -> None:
        logger.info("[dry-run] pump4.ch%d stop", channel)
        self.running.discard(("pump4", channel))

    def pump4_channel_status(self, channel: int) -> Any:
        return {
            "running": ("pump4", channel) in self.running,
            "rpm": self.rpms.get(channel, 0.0),
        }

    def stop_all(self, *args, **kwargs) -> None:
        logger.info("[dry-run] stop_all")
        self.running.clear()


class MockCamera:
    """Camera that creates empty placeholder TIFFs (1x1 byte files)."""

    def __init__(self, n_frames: int = 5) -> None:
        self._n_frames = n_frames
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        self._closed = True

    def capture(self, image_dir: Path, label: str) -> Path:
        target = image_dir / label
        target.mkdir(parents=True, exist_ok=True)
        for i in range(self._n_frames):
            (target / f"frame_{i + 1:05d}.tiff").write_bytes(b"\x00")
        logger.info("[dry-run] camera wrote %d stub frames to %s",
                    self._n_frames, target)
        return target


class MockInferenceClient:
    """Returns synthetic particle data correlated with Q_as and AS_ratio.

    The synthetic 'best' is at (Q_as, AS_ratio) = (4.0, 3.0); the objective
    surface is smooth so BO converges visibly. Particles per frame ~ 50.
    """

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)
        self._closed = False
        self._latest_inputs: tuple[float, float] | None = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        self._closed = True

    def health(self) -> bool:
        return True

    def set_inputs(self, q_as: float, as_ratio: float) -> None:
        """Mocks aren't really stateless; orchestrator can tell us conditions."""
        self._latest_inputs = (q_as, as_ratio)

    def _synth_particles(self, n: int) -> pd.DataFrame:
        q_as, as_r = self._latest_inputs or (4.0, 3.0)
        # Smooth quadratic bowl in (Q_as, AS_ratio)
        dq = q_as - 4.0
        dr = as_r - 3.0
        # Mean particle diameter target moves with conditions
        mean_d = 30.0 + 2.0 * dq - 5.0 * dr
        std_d = 5.0 + abs(dq) + abs(dr)  # worse spread away from optimum
        diameters = np.clip(self._rng.normal(mean_d, std_d, size=n), 1.0, None)
        aspect = np.clip(self._rng.normal(1.2 + 0.1 * abs(dr), 0.15, size=n),
                         1.0, None)
        widths = diameters / np.sqrt(aspect)
        lengths = diameters * np.sqrt(aspect)
        areas = np.pi * (diameters / 2.0) ** 2
        perimeters = np.pi * diameters
        circularity = 4 * np.pi * areas / np.maximum(perimeters ** 2, 1e-9)
        convexity = np.clip(self._rng.normal(0.95, 0.02, size=n), 0.5, 1.0)
        ce_diameter = diameters
        convex_perimeter = perimeters * (1.0 / np.maximum(convexity, 1e-3))
        return pd.DataFrame(
            {
                "width": widths,
                "length": lengths,
                "area": areas,
                "perimeter": perimeters,
                "circularity": circularity,
                "convexity": convexity,
                "ce_diameter": ce_diameter,
                "convex_perimeter": convex_perimeter,
            }
        )

    def predict_one(self, image_path: Path) -> pd.DataFrame:
        n = int(self._rng.integers(30, 70))
        df = self._synth_particles(n)
        df["source_image"] = image_path.name
        return df

    def predict_directory(self, image_dir: Path) -> pd.DataFrame:
        images = list(image_dir.glob("*.tiff"))
        if not images:
            raise FileNotFoundError(f"No TIFFs in {image_dir}")
        return pd.concat([self.predict_one(p) for p in images], ignore_index=True)
