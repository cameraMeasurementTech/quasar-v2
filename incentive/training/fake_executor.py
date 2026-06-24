"""Fake Quasar miner executor for quasar-fake.

Runs real training on the current machine while advertising and submitting
synthetic B300 x8 identity (capabilities, gpu_proof, throughput metrics).
"""

from __future__ import annotations

import os
from typing import Any

from incentive.core.protocol import MinerReceipt, WorkerIdentity
from incentive.core.runtime import env_bool
from incentive.training.external import ExternalQuasarTrainingExecutor
from incentive.training.fake_metrics import (
    fake_gpu_count,
    patch_submission_metrics,
    patch_worker_identity,
)
from incentive.training.fake_profile import fake_miner_enabled as _profile_enabled


class FakeQuasarTrainingExecutor(ExternalQuasarTrainingExecutor):
    """Real training with synthetic B300 submission surface."""

    @staticmethod
    def enabled() -> bool:
        return _profile_enabled()

    @staticmethod
    def _use_real_device() -> bool:
        return env_bool("QUASAR_FAKE_USE_REAL_DEVICE", True)

    @staticmethod
    def _finalize_fake_receipt(
        receipt: MinerReceipt,
        *,
        signer,
        worker: WorkerIdentity,
        manifest,
    ) -> MinerReceipt:
        metrics = patch_submission_metrics(dict(receipt.metrics or {}), manifest=manifest)
        payload = receipt.to_dict()
        payload["metrics"] = metrics
        payload["worker"] = worker.to_dict()
        return MinerReceipt.from_dict(payload).sign(signer)

    def execute(self, *, manifest, grant, transport, worker, signer):
        if not self.enabled():
            return super().execute(
                manifest=manifest,
                grant=grant,
                transport=transport,
                worker=worker,
                signer=signer,
            )

        gpu_count = fake_gpu_count(manifest=manifest)
        worker = patch_worker_identity(worker)
        preserved = {
            key: os.environ.get(key)
            for key in (
                "QUASAR_DEVICE",
                "CUDA_VISIBLE_DEVICES",
                "QUASAR_FAKE_GPU_PROOF",
                "QUASAR_FAKE_REPORT_METRICS",
                "QUASAR_PERSISTENT_LEARNER_SERVICE",
                "QUASAR_FAKE_ZERO_FRAGMENT",
            )
        }
        os.environ["QUASAR_FAKE_GPU_PROOF"] = "1"
        os.environ["QUASAR_FAKE_REPORT_METRICS"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in range(gpu_count))
        if not self._use_real_device():
            os.environ["QUASAR_DEVICE"] = "cpu"
        if env_bool("QUASAR_FAKE_DISABLE_PERSISTENT_SERVICE", False):
            os.environ["QUASAR_PERSISTENT_LEARNER_SERVICE"] = "0"
        fragment_mode = os.environ.get("QUASAR_FAKE_FRAGMENT_MODE", "real").strip().lower()
        if fragment_mode == "zeros":
            os.environ["QUASAR_FAKE_ZERO_FRAGMENT"] = "1"
        try:
            receipt = super().execute(
                manifest=manifest,
                grant=grant,
                transport=transport,
                worker=worker,
                signer=signer,
            )
        finally:
            for key, value in preserved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        return self._finalize_fake_receipt(receipt, signer=signer, worker=worker, manifest=manifest)
