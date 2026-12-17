"""Console entry point ``terraroute-lifecycle`` for store, drift, training, and registry ops."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as pa_ipc

from terraroute.data.contract import SweepExportReader
from terraroute.lifecycle.drift import (
    DriftMonitor,
    DriftThresholds,
    load_forecast_ledger,
)
from terraroute.lifecycle.harness import (
    PromotionPolicy,
    TrainingConfig,
    TrainingHarness,
)
from terraroute.lifecycle.registry import ModelRegistry
from terraroute.lifecycle.store import DatasetStore, GcsStorageAdapter
from terraroute.study.holdout import HoldoutGuard, load_frozen


def _optional_guard(holdout_dir: Path | None) -> HoldoutGuard | None:
    if holdout_dir is None:
        return None
    return HoldoutGuard(load_frozen(holdout_dir))


def _load_current_features(path: Path):
    if (path / "labels.arrow").is_file():
        reader = SweepExportReader(path, require_pairs=False)
        return reader.labels, None
    if path.suffix.lower() == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        rmse = df["rmse"] if "rmse" in df.columns else None
        return df, rmse
    with pa.OSFile(str(path), "rb") as source, pa_ipc.open_file(source) as reader:
        df = reader.read_all().to_pandas()
    rmse = df["rmse"] if "rmse" in df.columns else None
    return df, rmse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="terraroute-lifecycle",
        description="Manage TerraRoute dataset snapshots, drift checks, retraining, and registry.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a sweep export into the dataset store")
    p_ingest.add_argument("--store", type=Path, required=True)
    p_ingest.add_argument("--dataset", required=True)
    p_ingest.add_argument("--export", type=Path, required=True)
    p_ingest.add_argument("--holdout", type=Path, default=None)
    p_ingest.add_argument("--require-pairs", action="store_true")
    p_ingest.add_argument("--on-duplicate", choices=("skip", "replace", "error"), default="skip")

    p_sync = sub.add_parser("sync", help="Push or pull a dataset store prefix with gs://")
    p_sync.add_argument("--store", type=Path, required=True)
    p_sync.add_argument("--dataset", required=True)
    p_sync.add_argument("--remote", required=True)
    p_sync.add_argument("--direction", choices=("push", "pull"), required=True)

    p_snaps = sub.add_parser("snapshots", help="List dataset snapshots")
    p_snaps.add_argument("--store", type=Path, required=True)
    p_snaps.add_argument("--dataset", required=True)

    p_train = sub.add_parser("train", help="Run training or conformal recalibration")
    p_train.add_argument("--store", type=Path, required=True)
    p_train.add_argument("--registry", type=Path, required=True)
    p_train.add_argument("--dataset", required=True)
    p_train.add_argument("--estate", default="default")
    p_train.add_argument("--rung", type=int, default=3, choices=(2, 3, 4))
    p_train.add_argument("--seeds", type=int, nargs="+", default=[0])
    p_train.add_argument(
        "--mode",
        choices=("full_retrain", "recalibrate_conformal_only"),
        default="full_retrain",
    )
    p_train.add_argument("--promote", choices=("champion", "shadow", "none"), default="champion")
    p_train.add_argument("--tolerance-rmse", type=float, default=None)
    p_train.add_argument("--new-export", type=Path, nargs="*", default=[])
    p_train.add_argument("--holdout", type=Path, default=None)
    p_train.add_argument("--version-id", default=None)

    p_drift = sub.add_parser("drift", help="Evaluate drift against active champion")
    p_drift.add_argument("--registry", type=Path, required=True)
    p_drift.add_argument("--current", type=Path, required=True)
    p_drift.add_argument("--ledger", type=Path, default=None)
    p_drift.add_argument("--out", type=Path, default=None)

    p_retrain = sub.add_parser("retrain", help="Check drift and retrain if triggered")
    p_retrain.add_argument("--store", type=Path, required=True)
    p_retrain.add_argument("--registry", type=Path, required=True)
    p_retrain.add_argument("--dataset", required=True)
    p_retrain.add_argument("--current", type=Path, required=True)
    p_retrain.add_argument("--ledger", type=Path, default=None)
    p_retrain.add_argument("--new-export", type=Path, nargs="*", default=[])
    p_retrain.add_argument("--holdout", type=Path, default=None)
    p_retrain.add_argument("--promote", choices=("champion", "shadow", "none"), default="champion")

    p_verify = sub.add_parser("verify", help="Verify SHA-256 pins for a version")
    p_verify.add_argument("--registry", type=Path, required=True)
    p_verify.add_argument("--version", required=True)

    p_promote = sub.add_parser("promote", help="Promote a verified version to shadow or champion")
    p_promote.add_argument("--registry", type=Path, required=True)
    p_promote.add_argument("--version", required=True)
    p_promote.add_argument("--role", choices=("champion", "shadow"), required=True)
    p_promote.add_argument("--reason", default="manual promotion")

    p_rollback = sub.add_parser("rollback", help="Roll back active champion to an earlier version")
    p_rollback.add_argument("--registry", type=Path, required=True)
    p_rollback.add_argument("--version", required=True)
    p_rollback.add_argument("--reason", default="manual rollback")

    p_status = sub.add_parser("status", help="Inspect champion, shadow, and versions")
    p_status.add_argument("--registry", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            store = DatasetStore(args.store)
            snap = store.ingest_export(
                args.dataset,
                args.export,
                holdout_guard=_optional_guard(args.holdout),
                require_pairs=args.require_pairs,
                on_duplicate=args.on_duplicate,
            )
            print(json.dumps(snap.to_dict(), indent=2))
            return 0

        if args.command == "sync":
            adapter = GcsStorageAdapter()
            store = DatasetStore(args.store)
            if args.direction == "push":
                uri = adapter.push_dataset(store, args.dataset, args.remote)
                print(json.dumps({"pushed": uri}, indent=2))
            else:
                path = adapter.pull_dataset(store, args.dataset, args.remote)
                print(json.dumps({"pulled": str(path)}, indent=2))
            return 0

        if args.command == "snapshots":
            store = DatasetStore(args.store)
            snaps = [s.to_dict() for s in store.list_snapshots(args.dataset)]
            print(json.dumps(snaps, indent=2))
            return 0

        if args.command == "train":
            harness = TrainingHarness(DatasetStore(args.store), ModelRegistry(args.registry))
            res = harness.run(
                TrainingConfig(
                    dataset_id=args.dataset,
                    estate=args.estate,
                    rungs=(args.rung,),
                    seeds=tuple(args.seeds),
                    mode=args.mode,
                    promote_mode=args.promote,
                    tolerance_rmse=args.tolerance_rmse,
                    version_id=args.version_id,
                ),
                new_exports=args.new_export,
                holdout_guard=_optional_guard(args.holdout),
                policy=PromotionPolicy(),
            )
            print(
                json.dumps(
                    {
                        "version_id": res.version_id,
                        "snapshot_id": res.snapshot_id,
                        "mode": res.mode,
                        "promotion": asdict(res.promotion),
                        "lineage": res.lineage.to_dict(),
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "drift":
            registry = ModelRegistry(args.registry)
            champion = registry.load_champion()
            if champion is None:
                raise ValueError("no active champion registered")
            df, actual_rmse = _load_current_features(args.current)
            ledger = None if args.ledger is None else load_forecast_ledger(args.ledger)
            report = DriftMonitor.evaluate(
                champion.reference_stats,
                df,
                actual_rmse=actual_rmse,
                applicability_model=champion.applicability,
                forecast_ledger=ledger,
                thresholds=DriftThresholds(),
            )
            if args.out is not None:
                report.save(args.out)
            print(json.dumps(report.to_dict(), indent=2))
            return 0

        if args.command == "retrain":
            harness = TrainingHarness(DatasetStore(args.store), ModelRegistry(args.registry))
            df, actual_rmse = _load_current_features(args.current)
            ledger = None if args.ledger is None else load_forecast_ledger(args.ledger)
            res = harness.run_drift_retraining_cycle(
                dataset_id=args.dataset,
                current_features=df,
                actual_rmse=actual_rmse,
                forecast_ledger=ledger,
                new_exports=args.new_export,
                holdout_guard=_optional_guard(args.holdout),
                promote_mode=args.promote,
            )
            print(
                json.dumps(
                    {
                        "retrained": res.retrained,
                        "fallback_validate_first": res.fallback_validate_first,
                        "drift_report": res.drift_report.to_dict(),
                        "version_id": None if res.run_result is None else res.run_result.version_id,
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "verify":
            registry = ModelRegistry(args.registry)
            pins = registry.verify_version(args.version)
            print(json.dumps({"verified": args.version, "files": pins["files"]}, indent=2))
            return 0

        if args.command == "promote":
            registry = ModelRegistry(args.registry)
            if args.role == "champion":
                lin = registry.promote_to_champion(args.version, reasons=[args.reason])
            else:
                lin = registry.promote_to_shadow(args.version, reasons=[args.reason])
            print(json.dumps(lin.to_dict(), indent=2))
            return 0

        if args.command == "rollback":
            registry = ModelRegistry(args.registry)
            lin = registry.rollback(args.version, reason=args.reason)
            print(json.dumps(lin.to_dict(), indent=2))
            return 0

        registry = ModelRegistry(args.registry)
        print(
            json.dumps(
                {
                    "champion": registry.get_champion_id(),
                    "shadow": registry.get_shadow_id(),
                    "versions": [v.to_dict() for v in registry.list_versions()],
                },
                indent=2,
            )
        )
        return 0
    except (OSError, RuntimeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
