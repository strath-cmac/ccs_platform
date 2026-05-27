"""Basler camera wrapper for long-running experiment loops.

Design notes:
  - The device handle is opened once at construction and closed in ``close()``.
    Each ``capture()`` call starts a fresh grabbing session, so a failure in
    one experiment doesn't poison subsequent ones.
  - ``StopGrabbing`` is always called via try/finally so we don't leak the
    grabbing state on exceptions.
  - File naming is ISO-8601-ish and sortable (replaces the original mixed
    format).
  - ``PylonImage.Release()`` is called once per grabbed buffer.
  - A small number of warm-up frames are discarded so the first few
    auto-exposure transients don't end up in the dataset.
"""
from __future__ import annotations

import datetime as _dt
import logging
import time
from pathlib import Path
from typing import Optional, Protocol

from ..config import CameraConfig

logger = logging.getLogger(__name__)


# Late-import pypylon so dry-run can run on a machine without it.
def _import_pylon():
    from pypylon import pylon  # type: ignore

    return pylon


class CameraProtocol(Protocol):
    """Interface implemented by both real and mock cameras."""

    def capture(self, image_dir: Path, label: str) -> Path: ...
    def close(self) -> None: ...
    def __enter__(self) -> "CameraProtocol": ...
    def __exit__(self, exc_type, exc, tb) -> None: ...


class BaslerCamera:
    """Long-lived Basler camera handle."""

    def __init__(self, cfg: CameraConfig):
        self._cfg = cfg
        self._pylon = _import_pylon()
        self._cam = self._pylon.InstantCamera(
            self._pylon.TlFactory.GetInstance().CreateFirstDevice()
        )
        self._cam.Open()
        self._configure()
        self._closed = False

    def _configure(self) -> None:
        cam = self._cam
        # Turn auto-features off (best-effort; not all models expose these)
        for node_name in ("ExposureAuto", "GainAuto"):
            node = getattr(cam, node_name, None)
            if node is not None:
                try:
                    node.SetValue("Off")
                except Exception:
                    logger.debug("Camera: could not disable %s", node_name)

        cam.ExposureTime.SetValue(self._cfg.exposure_us)
        cam.PixelFormat.Value = self._cfg.pixel_format
        if self._cfg.use_max_gain:
            try:
                cam.Gain.Value = cam.Gain.Max
            except Exception:
                logger.debug("Camera: could not set max gain")
        cam.AcquisitionFrameRateEnable.SetValue(True)
        cam.AcquisitionFrameRate.SetValue(self._cfg.frame_rate_hz)
        logger.info(
            "Camera configured: exposure=%dus pixfmt=%s fps=%.2f",
            self._cfg.exposure_us,
            self._cfg.pixel_format,
            self._cfg.frame_rate_hz,
        )

    def __enter__(self) -> "BaslerCamera":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._cam.IsGrabbing():
                self._cam.StopGrabbing()
        except Exception:
            logger.exception("Camera: StopGrabbing on close failed")
        try:
            self._cam.Close()
        except Exception:
            logger.exception("Camera: Close failed")
        self._closed = True

    def capture(self, image_dir: Path, label: str) -> Path:
        """Grab frames for ``capture_duration_s`` and save TIFFs.

        ``image_dir`` is the parent directory; a subfolder named ``label`` is
        created underneath. Returns that subfolder.
        """
        if self._closed:
            raise RuntimeError("Camera is closed")

        target_dir = image_dir / label
        target_dir.mkdir(parents=True, exist_ok=True)

        pylon = self._pylon
        img = pylon.PylonImage()
        saved = 0
        warmup_remaining = self._cfg.warmup_frames

        self._cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        t0 = time.monotonic()
        try:
            while self._cam.IsGrabbing():
                if time.monotonic() - t0 >= self._cfg.capture_duration_s:
                    break
                # The 2000ms timeout matches the original; if no frame arrives
                # in 2s we'd rather raise than hang the loop indefinitely.
                with self._cam.RetrieveResult(
                    2000, pylon.TimeoutHandling_ThrowException
                ) as result:
                    if not result.GrabSucceeded():
                        logger.warning("Camera: grab failed, skipping frame")
                        continue
                    if warmup_remaining > 0:
                        warmup_remaining -= 1
                        continue
                    img.AttachGrabResultBuffer(result)
                    try:
                        ts = _dt.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
                        filename = target_dir / f"frame_{saved + 1:05d}_{ts}.tiff"
                        img.Save(pylon.ImageFileFormat_Tiff, str(filename))
                    finally:
                        img.Release()
                    saved += 1
        finally:
            try:
                self._cam.StopGrabbing()
            except Exception:
                logger.exception("Camera: StopGrabbing failed")

        logger.info("Camera: captured %d frames into %s", saved, target_dir)
        if saved == 0:
            raise RuntimeError(f"Camera captured 0 frames (target={target_dir})")
        return target_dir
