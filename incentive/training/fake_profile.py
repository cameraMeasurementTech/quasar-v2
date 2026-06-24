"""Synthetic miner capability profile for quasar-fake local / protocol testing."""

from __future__ import annotations

import os
import socket
from typing import Any

from incentive.core.location import detect_public_location
from incentive.core.runtime import env_bool


def fake_miner_enabled() -> bool:
    return env_bool("QUASAR_FAKE_MINER", False)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def b300_fake_capabilities(
    *,
    worker_id: str,
    hotkey: str = "",
    gpu_count: int | None = None,
    tokens_per_second: float | None = None,
    worker_group_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build heartbeat capabilities that advertise a grouped B300 node."""

    count = gpu_count if gpu_count is not None else _env_int("QUASAR_FAKE_GPU_COUNT", 8)
    tps = tokens_per_second if tokens_per_second is not None else _env_float("QUASAR_FAKE_TOKENS_PER_SECOND", 105_000.0)
    gpu_name = os.environ.get("QUASAR_FAKE_GPU_NAME", "B300").strip() or "B300"
    vram_mb = _env_int("QUASAR_FAKE_VRAM_MB", 278_528)
    hostname = socket.gethostname()
    group_id = worker_group_id or (f"{hotkey or worker_id}-group0" if hotkey or worker_id else "fake-group0")
    gpu_ids = [str(index) for index in range(count)]
    gpus = [
        {
            "index": index,
            "id": gpu_ids[index],
            "name": gpu_name,
            "vram_mb": vram_mb,
        }
        for index in range(count)
    ]
    learner_id = f"{hotkey}:{worker_id}" if hotkey else worker_id
    capabilities: dict[str, Any] = {
        "role": "miner",
        "roles": ["miner"],
        "worker_id": worker_id,
        "host": hostname,
        "hostname": hostname,
        "launch_mode": "grouped",
        "worker_group_id": group_id,
        "device": "cuda:0",
        "device_group": [f"cuda:{index}" for index in range(count)],
        "device_count": count,
        "placement": "single_host",
        "world_size": count,
        "supported_modes": sorted({"grouped", "multi_gpu", "single_gpu"}),
        "gpu_available": True,
        "cuda_ok": True,
        "nccl_available": count > 1,
        "gpu_count": count,
        "n_gpus": count,
        "node_gpu_count": count,
        "gpu_indices": list(range(count)),
        "gpu_ids": gpu_ids,
        "node_gpu_ids": gpu_ids,
        "multi_gpu": count > 1,
        "cuda_visible_devices": ",".join(gpu_ids),
        "training_device": "cuda:0",
        "accelerator": "cuda",
        "gpus": gpus,
        "total_vram_mb": vram_mb * count,
        "min_vram_mb": vram_mb,
        "vram_mb": vram_mb,
        "gpu_class": gpu_name,
        "tokens_per_second": float(tps),
        "tok_s": float(tps),
        "tokens_per_sec": float(tps),
        "learner_id": learner_id,
        "learner_runtime": "persistent",
        "persistent_model_state": True,
        "persistent_optimizer_state": True,
        "async_fragment_sync": True,
        "fake_miner": True,
    }
    location = detect_public_location()
    if location is not None:
        capabilities["location"] = location
    capabilities.update(extra or {})
    return capabilities
