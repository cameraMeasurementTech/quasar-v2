"""Swappable training task adapters."""

from .base import TaskExecutor, TaskSpec
from incentive.core.runtime import env_bool
from incentive.training.external import ExternalQuasarTrainingExecutor
from incentive.training.fake_executor import FakeQuasarTrainingExecutor

from .local_protocol import LocalProtocolTaskExecutor


def default_task_executors():
    local = LocalProtocolTaskExecutor()
    external = FakeQuasarTrainingExecutor() if env_bool("QUASAR_FAKE_MINER", False) else ExternalQuasarTrainingExecutor()
    return {
        (local.task, local.task_version): local,
        (external.task, external.task_version): external,
    }

__all__ = [
    "ExternalQuasarTrainingExecutor",
    "FakeQuasarTrainingExecutor",
    "LocalProtocolTaskExecutor",
    "TaskExecutor",
    "TaskSpec",
    "default_task_executors",
]
