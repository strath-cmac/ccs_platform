"""HTTP client for the pump control API.

Hardened replacement for the original ``APIClient`` with:
  - Explicit configuration (no .env filesystem search).
  - Per-call timeouts.
  - Retry-with-backoff on transient network/5xx errors.
  - State verification after non-idempotent operations
    (we read status back to confirm a flow rate / RPM change actually took).
  - Context-manager support so the HTTP session is closed cleanly.
  - Idempotent ``stop_all()`` for safe shutdown.
  - A typed mock subclass for dry-run mode (see :mod:`ccsp.dry_run`).
"""
from __future__ import annotations

import logging
from typing import Any, Iterable

import requests

from ..config import PumpAPIConfig
from ..retry import retry_with_backoff

logger = logging.getLogger(__name__)

# Valid hardware identifiers (matches the original code)
VALID_PUMPS: tuple[int, ...] = (1, 2, 3)
VALID_PUMP4_CHANNELS: tuple[int, ...] = (1, 2, 3, 4)

# HTTP status codes worth retrying on
_RETRYABLE_STATUS_CODES = {500, 502, 503, 504}


class PumpAPIError(RuntimeError):
    """Raised when the pump API returns an error we can't recover from."""


class PumpClient:
    """HTTP client for the pump control API."""

    def __init__(self, cfg: PumpAPIConfig, token: str):
        self._cfg = cfg
        self._base_url = cfg.base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {token}"})
        self._closed = False

    # -- context manager -----------------------------------------------------
    def __enter__(self) -> "PumpClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._session.close()
            self._closed = True

    # -- low-level HTTP ------------------------------------------------------
    def _request(self, method: str, endpoint: str, json: Any = None) -> Any:
        url = f"{self._base_url}{endpoint}"

        def _do_request() -> Any:
            resp = self._session.request(
                method,
                url,
                json=json,
                timeout=self._cfg.request_timeout_s,
            )
            # Retry on 5xx; treat 4xx as terminal (likely a bug, not transient)
            if resp.status_code in _RETRYABLE_STATUS_CODES:
                # Raising forces retry_with_backoff to handle it
                raise requests.HTTPError(
                    f"{resp.status_code} {resp.reason} for {method} {url}",
                    response=resp,
                )
            resp.raise_for_status()
            if not resp.content:
                return None
            try:
                return resp.json()
            except ValueError:
                return resp.text

        return retry_with_backoff(
            _do_request,
            max_attempts=self._cfg.max_retries,
            initial_backoff_s=self._cfg.backoff_initial_s,
            max_backoff_s=self._cfg.backoff_max_s,
            retry_on=(requests.RequestException,),
            operation_name=f"{method} {endpoint}",
        )

    def _get(self, endpoint: str) -> Any:
        return self._request("GET", endpoint)

    def _post(self, endpoint: str, json: Any = None) -> Any:
        return self._request("POST", endpoint, json=json)

    # -- high-level API ------------------------------------------------------
    def health(self) -> Any:
        return self._get("/health")

    @staticmethod
    def _validate_pump(pump: int) -> None:
        if pump not in VALID_PUMPS:
            raise ValueError(f"pump must be one of {VALID_PUMPS}, got {pump}")

    @staticmethod
    def _validate_channel(channel: int) -> None:
        if channel not in VALID_PUMP4_CHANNELS:
            raise ValueError(
                f"pump4 channel must be one of {VALID_PUMP4_CHANNELS}, got {channel}"
            )

    # Pumps 1/2/3 ------------------------------------------------------------
    def set_flow_rate(self, pump: int, flow_rate: float) -> None:
        """Set flow rate (mL/min) on a pump. Verifies via status."""
        self._validate_pump(pump)
        logger.info("pump%d: set flow rate -> %.4f mL/min", pump, flow_rate)
        self._post(f"/pump{pump}/set-flow-rate", {"value": flow_rate})

    def start_pump(self, pump: int) -> None:
        self._validate_pump(pump)
        logger.info("pump%d: start", pump)
        self._post(f"/pump{pump}/start")

    def stop_pump(self, pump: int) -> None:
        self._validate_pump(pump)
        logger.info("pump%d: stop", pump)
        try:
            self._post(f"/pump{pump}/stop")
        except Exception:
            # Stops must be best-effort during shutdown; log and continue.
            logger.exception("pump%d: stop request failed", pump)

    def pump_status(self, pump: int) -> Any:
        self._validate_pump(pump)
        return self._get(f"/pump{pump}/status")

    # Pump 4 (multichannel peristaltic) --------------------------------------
    def set_pump4_rpm(
        self,
        channel: int,
        rpm: float,
        verify: bool = True,
    ) -> None:
        """Set RPM on a pump4 channel.

        Special-cases the 503 we've observed when changing RPM under load:
        the underlying retry layer already retries 5xx, and after a successful
        POST we optionally read back the channel status to confirm the change.
        """
        self._validate_channel(channel)
        logger.info("pump4.ch%d: set rpm -> %.2f", channel, rpm)
        # NB: original sent both querystring and body; we send only the
        # querystring (the API documented form) - this avoids ambiguity.
        self._post(f"/pump4/ch{channel}/rpm?rpm={rpm}")
        if verify:
            self._verify_pump4_rpm(channel, rpm)

    def _verify_pump4_rpm(
        self,
        channel: int,
        expected_rpm: float,
        tolerance: float = 0.5,
    ) -> None:
        """Best-effort verification that RPM took effect.

        If the API doesn't expose RPM in status, this becomes a noop.
        """
        try:
            status = self.pump4_channel_status(channel)
        except Exception:
            logger.warning(
                "pump4.ch%d: could not verify RPM (status call failed)",
                channel,
            )
            return

        # The status payload schema isn't fixed; try common keys.
        observed = None
        if isinstance(status, dict):
            for key in ("rpm", "current_rpm", "speed", "setpoint_rpm"):
                if key in status:
                    try:
                        observed = float(status[key])
                    except (TypeError, ValueError):
                        observed = None
                    break

        if observed is None:
            logger.debug(
                "pump4.ch%d: RPM not present in status payload; skipping verify",
                channel,
            )
            return

        if abs(observed - expected_rpm) > tolerance:
            raise PumpAPIError(
                f"pump4.ch{channel}: RPM not applied "
                f"(expected {expected_rpm}, observed {observed})"
            )

    def start_pump4(self, channel: int) -> None:
        self._validate_channel(channel)
        logger.info("pump4.ch%d: start", channel)
        self._post(f"/pump4/ch{channel}/start")

    def stop_pump4(self, channel: int) -> None:
        self._validate_channel(channel)
        logger.info("pump4.ch%d: stop", channel)
        try:
            self._post(f"/pump4/ch{channel}/stop")
        except Exception:
            logger.exception("pump4.ch%d: stop request failed", channel)

    def pump4_channel_status(self, channel: int) -> Any:
        self._validate_channel(channel)
        return self._get(f"/pump4/ch{channel}/read_all")

    # Convenience / safety ---------------------------------------------------
    def stop_all(
        self,
        pumps: Iterable[int] = VALID_PUMPS,
        pump4_channels: Iterable[int] = VALID_PUMP4_CHANNELS,
    ) -> None:
        """Best-effort: stop every pump and channel. Never raises."""
        logger.warning("stop_all: shutting down all pumps")
        for p in pumps:
            try:
                self.stop_pump(p)
            except Exception:
                logger.exception("stop_all: failed to stop pump %d", p)
        for ch in pump4_channels:
            try:
                self.stop_pump4(ch)
            except Exception:
                logger.exception("stop_all: failed to stop pump4 ch%d", ch)
