"""Configuration loader for the crystallisation screening platform.

All runtime configuration lives in a single YAML file plus environment
variables for secrets (the API token). We deliberately do not search the
filesystem for stray .env files; the config path is explicit.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


class PumpAPIConfig(BaseModel):
    base_url: str
    token_env_var: str = "CCSP_PUMP_API_TOKEN"
    request_timeout_s: float = 10.0
    max_retries: int = 5
    backoff_initial_s: float = 1.0
    backoff_max_s: float = 30.0


class CameraConfig(BaseModel):
    exposure_us: int = 1200
    pixel_format: str = "Mono8"
    frame_rate_hz: float = 1.0
    capture_duration_s: int = 100
    use_max_gain: bool = True
    # Number of warm-up frames to discard at start of grab
    warmup_frames: int = 2


class InferenceConfig(BaseModel):
    base_url: str  # e.g. http://127.0.0.1:8001
    request_timeout_s: float = 60.0
    max_retries: int = 3
    backoff_initial_s: float = 2.0


class WorkflowTimingConfig(BaseModel):
    """Named durations replace the ad-hoc time.sleep() calls in the old code."""

    fill_and_steady_state_s: int = 240  # was 4*60
    flush_high_rpm_duration_s: int = 30
    imaging_flow_settle_s: int = 20
    cleaning_duration_s: int = 300


class Pump4SequenceConfig(BaseModel):
    """The pump4 channel used for transfer/imaging flow."""

    channel: int = 3
    flush_rpm: float = 60.0
    imaging_rpm: float = 5.0


class SafetyBoundsConfig(BaseModel):
    """Hard physical limits the optimizer must not exceed."""

    antisolvent_flowrate_min: float = 1.0
    antisolvent_flowrate_max: float = 10.0
    as_ratio_min: float = 1.0
    as_ratio_max: float = 10.0
    # Derived constraint: solution flow rate floor (pump can't go below this)
    solution_flowrate_min: float = 0.2
    solution_flowrate_max: float = 10.0


class OptimizerConfig(BaseModel):
    """Bayesian optimization settings."""

    n_initial_sobol: int = 5
    min_points_for_gp: int = 4
    acquisition: Literal["logei", "ucb", "pi"] = "logei"
    ucb_beta: float = 2.0
    num_restarts: int = 20
    raw_samples: int = 256
    objective_name: str = "narrow_psd_low_aspect"
    # Treat objective as something to maximize internally; objective module
    # is responsible for sign conventions.
    seed: int = 42


class StorageConfig(BaseModel):
    root_dir: Path
    sqlite_filename: str = "experiments.sqlite"
    experiments_csv: str = "experiments_summary.csv"
    images_subdir: str = "images"
    per_image_csv_subdir: str = "image_analysis"

    @field_validator("root_dir", mode="before")
    @classmethod
    def expand(cls, v: str | Path) -> Path:
        return Path(v).expanduser().resolve()


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_dir: Path = Path("logs")
    file_max_bytes: int = 5_000_000
    backup_count: int = 5

    @field_validator("log_dir", mode="before")
    @classmethod
    def expand(cls, v: str | Path) -> Path:
        return Path(v).expanduser().resolve()


class RunConfig(BaseModel):
    """Top-level run config."""
    run_name: str = "default_run"
    n_experiments: int = 20
    dry_run: bool = False
    # Path to a CSV of historical results to warm-start BO from.
    warm_start_csv: Optional[Path] = None
    # Pump numbering: which pump is solution vs antisolvent (matches original).
    solution_pump_number: int = 1
    antisolvent_pump_number: int = 3
    active_pumps: list[int] = [1, 3]        # only these get stopped in stop_all
    active_pump4_channels: list[int] = [3]

    @field_validator("warm_start_csv", mode="before")
    @classmethod
    def expand_csv(cls, v: Optional[str | Path]) -> Optional[Path]:
        if v is None or v == "":
            return None
        return Path(v).expanduser().resolve()


class AppConfig(BaseModel):
    run: RunConfig
    pump_api: PumpAPIConfig
    camera: CameraConfig
    inference: InferenceConfig
    timing: WorkflowTimingConfig
    pump4: Pump4SequenceConfig
    safety: SafetyBoundsConfig
    optimizer: OptimizerConfig
    storage: StorageConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> "AppConfig":
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)

    def get_pump_api_token(self) -> str:
        token = os.environ.get(self.pump_api.token_env_var)
        if not token:
            raise RuntimeError(
                f"Pump API token not found in environment variable "
                f"'{self.pump_api.token_env_var}'. Export it before running."
            )
        return token
