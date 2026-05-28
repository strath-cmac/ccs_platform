"""HTTP client for the Jetson YOLO inference server.

The server exposes ``POST /predict`` accepting a TIFF and returning a CSV
of per-particle features. This client aggregates per-frame CSVs into a
single per-experiment DataFrame.
"""
from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from ..config import InferenceConfig
from ..retry import retry_with_backoff

logger = logging.getLogger(__name__)

# Required columns we expect from the YOLO server's CSV output.
# If the server returns a superset, that's fine; we keep extras.
EXPECTED_FEATURE_COLUMNS = {
    "width",
    "length",
    "area",
    "perimeter",
    "circularity",
    "convexity",
    "ce_diameter",
    "convex_perimeter",
}


class InferenceClient:
    def __init__(self, cfg: InferenceConfig):
        self._cfg = cfg
        self._base_url = cfg.base_url.rstrip("/")
        self._session = requests.Session()
        self._closed = False

    def __enter__(self) -> "InferenceClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._session.close()
            self._closed = True

    def health(self) -> bool:
        try:
            r = self._session.get(
                f"{self._base_url}/health", timeout=self._cfg.request_timeout_s
            )
            return r.ok
        except requests.RequestException:
            return False

    def predict_one(self, image_path: Path) -> pd.DataFrame:
        """Send one image to the inference server, return per-particle DF."""
        url = f"{self._base_url}/predict"

        def _do_request() -> pd.DataFrame:
            with image_path.open("rb") as f:
                resp = self._session.post(
                    url,
                    files={"file": (image_path.name, f, "image/tiff")},
                    timeout=self._cfg.request_timeout_s,
                )
            resp.raise_for_status()
            if not resp.text.strip():
                logger.debug("%s: server returned empty response (no particles)", image_path.name)
                return pd.DataFrame()
            df = pd.read_csv(StringIO(resp.text))
            return df

        return retry_with_backoff(
            _do_request,
            max_attempts=self._cfg.max_retries,
            initial_backoff_s=self._cfg.backoff_initial_s,
            retry_on=(requests.RequestException,),
            operation_name=f"predict({image_path.name})",
        )

    def predict_directory(self, image_dir: Path) -> pd.DataFrame:
        """Run inference on every TIFF in ``image_dir`` and concatenate.

        Adds a ``source_image`` column so downstream code can group/filter.
        Failures on individual images are logged but not fatal; we want one
        bad frame to not kill an experiment.
        """
        images = sorted(
            list(image_dir.glob("*.tiff")) + list(image_dir.glob("*.tif"))
        )
        if not images:
            raise FileNotFoundError(f"No TIFF images found in {image_dir}")

        per_frame: list[pd.DataFrame] = []
        n_failed = 0
        for img in images:
            try:
                df = self.predict_one(img)
                df = df.copy()
                df["source_image"] = img.name
                per_frame.append(df)
            except Exception:
                n_failed += 1
                logger.exception("Inference failed for %s", img.name)

        if not per_frame:
            raise RuntimeError(
                f"All {len(images)} inference calls failed for {image_dir}"
            )

        out = pd.concat(per_frame, ignore_index=True)
        logger.info(
            "Inference: %d/%d frames succeeded, %d particles total",
            len(images) - n_failed,
            len(images),
            len(out),
        )
        return out
