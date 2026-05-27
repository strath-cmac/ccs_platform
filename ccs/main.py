"""CLI entry point for the crystallisation screening platform.

Run with:

    python -m ccsp.main --config config.yaml

Options:
    --resume   Skip iterations already completed in the SQLite store.
    --dry-run  Force dry-run mode regardless of config (useful for tests).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import AppConfig
from .logging_setup import setup_logging


logger = logging.getLogger("ccsp.main")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Crystallisation screening orchestrator")
    p.add_argument("--config", required=True, type=Path, help="Path to YAML config")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the last completed iteration in the SQLite store.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Override config to force dry-run (mock hardware).",
    )
    return p.parse_args(argv)


def _build_runner(cfg: AppConfig):
    """Wire dependencies. Returns a configured ExperimentRunner."""
    # Imports inside the function so dry-run on a machine without pypylon /
    # botorch installed still works for the *config* subcommand etc.
    from .experiment.runner import ExperimentRunner
    from .experiment.store import ExperimentStore
    from .optimization.bo import BayesOptimizer

    storage_root = cfg.storage.root_dir
    images_root = storage_root / cfg.storage.images_subdir
    per_image_csv_root = storage_root / cfg.storage.per_image_csv_subdir
    images_root.mkdir(parents=True, exist_ok=True)
    per_image_csv_root.mkdir(parents=True, exist_ok=True)

    store = ExperimentStore(
        root_dir=storage_root,
        sqlite_filename=cfg.storage.sqlite_filename,
        summary_csv=cfg.storage.experiments_csv,
    )

    optimizer = BayesOptimizer(cfg.optimizer, cfg.safety)

    # Warm-start from external CSV first (if provided), then from this run's
    # own SQLite history (so resume picks up where it left off).
    if cfg.run.warm_start_csv:
        optimizer.warm_start_from_csv(cfg.run.warm_start_csv)
    hist = store.load_history_for_bo(cfg.run.run_name)
    for _, row in hist.iterrows():
        optimizer.add_observation(
            float(row["antisolvent_flowrate"]),
            float(row["as_ratio"]),
            float(row["objective"]),
        )
    optimizer.maybe_skip_sobol()
    logger.info(
        "Optimizer initialized with %d historical observations",
        optimizer.n_observations(),
    )

    if cfg.run.dry_run:
        from .dry_run import MockCamera, MockInferenceClient, MockPumpClient

        pump = MockPumpClient()
        camera = MockCamera()
        inference = MockInferenceClient()
        logger.warning("DRY-RUN MODE: using mock hardware")
    else:
        from .hardware.camera import BaslerCamera
        from .hardware.pump_client import PumpClient
        from .analysis.inference_client import InferenceClient

        token = cfg.get_pump_api_token()
        pump = PumpClient(cfg.pump_api, token)
        camera = BaslerCamera(cfg.camera)
        inference = InferenceClient(cfg.inference)

        # Pre-flight: ping inference server. Failure is not fatal (server may
        # come up shortly), but it's good to know now.
        if not inference.health():
            logger.warning(
                "Inference server health check failed at %s. "
                "Continuing; the per-image calls will retry.",
                cfg.inference.base_url,
            )

    return ExperimentRunner(
        cfg=cfg,
        pump=pump,
        camera=camera,
        inference=inference,
        optimizer=optimizer,
        store=store,
        images_root=images_root,
        per_image_csv_root=per_image_csv_root,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    cfg = AppConfig.from_yaml(args.config)
    if args.dry_run:
        cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"dry_run": True})})

    setup_logging(cfg.logging, cfg.run.run_name)
    logger.info("Loaded config from %s (run=%s)", args.config, cfg.run.run_name)

    start_iter = 0
    if args.resume:
        # Look up last completed iteration from store without building runner.
        from .experiment.store import ExperimentStore

        store = ExperimentStore(
            root_dir=cfg.storage.root_dir,
            sqlite_filename=cfg.storage.sqlite_filename,
            summary_csv=cfg.storage.experiments_csv,
        )
        last_done = store.last_completed_iteration(cfg.run.run_name)
        start_iter = last_done + 1
        logger.info("Resume: starting at iteration %d", start_iter)

    runner = _build_runner(cfg)
    exit_code = 0
    try:
        with runner:
            runner.run(start_iteration=start_iter)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        exit_code = 130
    except Exception:
        logger.exception("Run failed")
        exit_code = 1
    logger.info("Run finished with exit code %d", exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
