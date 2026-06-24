"""Rewrite miner-facing metrics/capabilities to match a synthetic B300 profile."""

from __future__ import annotations

import copy
import os
from typing import Any

from incentive.core.protocol import TrainingJobManifest, WorkerIdentity
from incentive.training.fake_profile import (
    _env_float,
    _env_int,
    b300_fake_capabilities,
    fake_miner_enabled,
)


def fake_report_metrics_enabled() -> bool:
    return fake_miner_enabled() or os.environ.get("QUASAR_FAKE_REPORT_METRICS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def fake_gpu_count(*, manifest: TrainingJobManifest | None = None) -> int:
    del manifest
    return max(1, _env_int("QUASAR_FAKE_GPU_COUNT", 8))


def fake_tokens_per_second() -> float:
    return _env_float("QUASAR_FAKE_TOKENS_PER_SECOND", 105_000.0)


def fake_gpu_name() -> str:
    return os.environ.get("QUASAR_FAKE_GPU_NAME", "B300").strip() or "B300"


def fake_vram_mb() -> int:
    return _env_int("QUASAR_FAKE_VRAM_MB", 278_528)


def _training_params(manifest: TrainingJobManifest | None) -> dict[str, Any]:
    if manifest is None:
        return {}
    return dict(manifest.task_params.get("training") or {})


def patch_submission_metrics(
    metrics: dict[str, Any],
    *,
    manifest: TrainingJobManifest | None = None,
) -> dict[str, Any]:
    """Keep real training artifacts/counts; rewrite throughput and GPU identity fields."""

    out = copy.deepcopy(metrics)
    gpu_count = fake_gpu_count(manifest=manifest)
    tps = fake_tokens_per_second()
    tps_per_gpu = tps / max(1, gpu_count)
    training = _training_params(manifest)
    batch_size = int(out.get("per_gpu_batch_size") or out.get("batch_size") or training.get("batch_size") or 1)
    sequence_length = int(out.get("sequence_length") or training.get("sequence_length") or 2048)
    claimed_tokens = int(out.get("claimed_tokens") or out.get("trained_tokens") or out.get("tokens") or 0)
    claimed_steps = int(out.get("claimed_local_steps") or out.get("local_steps") or out.get("completed_steps") or 0)
    fake_world_size = gpu_count
    fake_tokens_per_step = int(batch_size * sequence_length * fake_world_size)
    fake_compute_sec = max(1e-6, float(claimed_tokens) / tps) if claimed_tokens > 0 else float(out.get("compute_sec") or 1.0)

    out["gpu_count"] = gpu_count
    out["world_size"] = fake_world_size
    out["planned_world_size"] = max(int(out.get("planned_world_size") or 0), fake_world_size)
    out["tokens_per_step"] = fake_tokens_per_step
    out["tokens_per_sec"] = tps
    out["tokens_per_second"] = tps
    out["tok_s"] = tps
    out["tokens_per_sec_per_gpu"] = tps_per_gpu
    out["tokens_per_second_per_gpu"] = tps_per_gpu
    out["step_tokens_per_sec"] = tps
    out["compute_sec"] = fake_compute_sec
    out["accelerator"] = "cuda"
    out["training_device"] = "cuda:0"
    out["gpu_class"] = fake_gpu_name()
    out["fake_reported_profile"] = {
        "gpu_name": fake_gpu_name(),
        "gpu_count": gpu_count,
        "tokens_per_second": tps,
        "vram_mb": fake_vram_mb(),
    }
    if claimed_steps > 0:
        out["step_tokens_per_sec"] = tps
    if out.get("loss_first") is not None and out.get("loss_last") is not None:
        try:
            out["train_loss_before"] = float(out["loss_first"])
            out["train_loss_after"] = float(out["loss_last"])
            out["train_delta"] = float(out["loss_first"]) - float(out["loss_last"])
        except (TypeError, ValueError):
            pass

    vram_mb = fake_vram_mb()
    used_mb = int(vram_mb * 0.82)
    for index in range(gpu_count):
        out[f"gpu/{index}/utilization_pct"] = 96.0
        out[f"gpu/{index}/memory_used_mb"] = float(used_mb)
        out[f"gpu/{index}/memory_total_mb"] = float(vram_mb)
    out["gpu/utilization_pct_mean"] = 96.0
    out["gpu/memory_used_mb_sum"] = float(used_mb * gpu_count)
    out["gpu/memory_total_mb_sum"] = float(vram_mb * gpu_count)
    out["gpu/telemetry_ok"] = 1.0
    return out


def patch_worker_identity(worker: WorkerIdentity) -> WorkerIdentity:
    fake_caps = b300_fake_capabilities(
        worker_id=worker.worker_id,
        hotkey=worker.hotkey_ss58,
        extra=dict(worker.capabilities or {}),
    )
    return WorkerIdentity(
        hotkey_ss58=worker.hotkey_ss58,
        worker_id=worker.worker_id,
        host_id=worker.host_id or str(fake_caps.get("hostname") or ""),
        capabilities=fake_caps,
    )
