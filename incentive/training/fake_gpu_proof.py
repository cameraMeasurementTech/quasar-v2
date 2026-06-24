"""Synthetic multi-GPU proof artifacts for quasar-fake miners."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any


def _synthetic_matmul_checksum(rank: int) -> float:
    base_sum = float(sum(range(1, 65)))
    return base_sum + 64.0 * float(rank + 1)


def write_synthetic_gpu_proof(
    *,
    path: str | Path,
    manifest: dict[str, Any],
    world_size: int,
    cuda_visible_devices: list[str] | None = None,
    gpu_name: str = "B300",
    completed_steps: int = 0,
    trained_tokens: int = 0,
) -> None:
    """Write a gpu_proof.json that satisfies ValidatorVerifier gpu_proof checks."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    visible = list(cuda_visible_devices or [str(index) for index in range(max(1, world_size))])
    if len(visible) < world_size:
        visible.extend(str(index) for index in range(len(visible), world_size))

    matmul_checksums = [_synthetic_matmul_checksum(rank) for rank in range(world_size)]
    allreduce_expected = float(sum(matmul_checksums))
    ranks: list[dict[str, Any]] = []
    for rank in range(world_size):
        local_rank = rank
        cuda_index = rank if rank < len(visible) else rank
        ranks.append(
            {
                "rank": int(rank),
                "local_rank": int(local_rank),
                "hostname": socket.gethostname(),
                "pid": int(os.getpid()),
                "cuda_available": True,
                "cuda_device_index": int(cuda_index),
                "cuda_device_name": gpu_name,
                "gpu_uuid": f"GPU-fake-{cuda_index:04d}",
                "matmul_checksum": float(matmul_checksums[rank]),
                "allreduce_checksum": allreduce_expected,
                "allreduce_ok": True,
            }
        )

    proof = {
        "schema_version": 1,
        "job_id": str(manifest.get("job_id") or os.environ.get("QUASAR_JOB_ID") or ""),
        "run_id": str(manifest.get("run_id") or os.environ.get("QUASAR_RUN_ID") or ""),
        "manifest_hash": str(manifest.get("manifest_hash") or ""),
        "requested_gpus": int(world_size),
        "visible_gpu_count": int(len(visible)),
        "cuda_visible_devices": ",".join(visible[:world_size]),
        "world_size": int(world_size),
        "rank_count": int(len(ranks)),
        "distributed": world_size > 1,
        "completed_steps": int(completed_steps),
        "trained_tokens": int(trained_tokens),
        "ranks": ranks,
        "fake_gpu_proof": True,
    }
    output_path.write_text(json.dumps(proof, sort_keys=True), encoding="utf-8")
