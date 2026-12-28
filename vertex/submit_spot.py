#!/usr/bin/env python3
"""Submit a standalone TerraRoute Wave-1 custom job to Vertex AI.

Defaults strictly to SPOT scheduling and explicit wall-clock timeouts to protect
the $200 project budget cap. STANDARD scheduling requires explicit opt-in
(reserved for the single preregistered E5 confirmatory run).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

DEFAULT_PROJECT = "aetherisvision-terraroute"
DEFAULT_REGION = "us-central1"
DEFAULT_IMAGE_CPU = (
    "us-central1-docker.pkg.dev/aetherisvision-terraroute/terraroute-wave1/runner:cpu"
)
DEFAULT_IMAGE_GPU = (
    "us-central1-docker.pkg.dev/aetherisvision-terraroute/terraroute-wave1/runner:gpu"
)
DEFAULT_SA = "terraroute-ingest@aetherisvision-terraroute.iam.gserviceaccount.com"
DEFAULT_BUCKET = "gs://av-terraroute-wave1-data"


def build_job_spec(args: argparse.Namespace) -> dict:
    if not math.isfinite(args.max_hours) or args.max_hours < 0.1 or args.max_hours > 24:
        raise ValueError("--max-hours must be a finite number between 0.1 and 24")

    machine_type = args.machine_type
    image_uri = args.image
    accelerator: dict | None = None
    if args.gpu:
        machine_type = machine_type or "n1-standard-8"
        image_uri = image_uri or DEFAULT_IMAGE_GPU
        accelerator = {
            "acceleratorType": "NVIDIA_TESLA_T4",
            "acceleratorCount": 1,
        }
    else:
        machine_type = machine_type or "n2-standard-16"
        image_uri = image_uri or DEFAULT_IMAGE_CPU

    machine_spec: dict = {"machineType": machine_type}
    if accelerator is not None:
        machine_spec.update(accelerator)

    worker_pool_spec = {
        "machineSpec": machine_spec,
        "replicaCount": 1,
        "diskSpec": {
            "bootDiskType": "pd-ssd",
            "bootDiskSizeGb": args.boot_disk_gb,
        },
        "containerSpec": {
            "imageUri": image_uri,
            "command": ["/bin/bash", "/app/vertex/run_job.sh"],
            "args": args.cmd,
            "env": [
                {"name": "TERRAROUTE_WAVE1_BUCKET", "value": args.bucket},
            ],
        },
    }

    return {
        "workerPoolSpecs": [worker_pool_spec],
        "serviceAccount": args.service_account,
        "scheduling": {
            "timeout": f"{int(args.max_hours * 3600)}s",
            "strategy": args.strategy,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Vertex display name")
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--service-account", default=DEFAULT_SA)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--image", default=None)
    parser.add_argument("--machine-type", default=None)
    parser.add_argument("--gpu", action="store_true", help="Attach 1x NVIDIA_TESLA_T4")
    parser.add_argument("--boot-disk-gb", type=int, default=150)
    parser.add_argument(
        "--strategy",
        choices=("SPOT", "STANDARD"),
        default="SPOT",
        help="Use SPOT by default; reserve STANDARD for E5 confirmatory runs",
    )
    parser.add_argument("--max-hours", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command passed to vertex/run_job.sh after '--'",
    )
    args = parser.parse_args()
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if not args.cmd:
        parser.error("Provide a command after '--', e.g. -- python -m terraroute...")

    spec = build_job_spec(args)
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(spec, tf, indent=2)
        spec_path = Path(tf.name)

    cmd = [
        "gcloud", "ai", "custom-jobs", "create",
        f"--project={args.project}",
        f"--region={args.region}",
        f"--display-name={args.name}",
        f"--config={spec_path}",
    ]
    try:
        subprocess.run(cmd, check=True)
    finally:
        spec_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
