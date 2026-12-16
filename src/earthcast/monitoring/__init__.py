"""Persistent ML monitoring package for EarthCast."""

from earthcast.monitoring.baselines import build_training_baselines, load_training_baselines
from earthcast.monitoring.contracts import SCHEMA_VERSION, PredictionRecordInput, ComponentOutputRecord
from earthcast.monitoring.delayed_labels import resolve_delayed_labels
from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.monitoring.replay_simulation import run_historical_monitoring_replay, run_synthetic_monitoring_scenario

__all__ = [
    "SCHEMA_VERSION",
    "PredictionRecordInput",
    "ComponentOutputRecord",
    "MonitoringRecorder",
    "build_training_baselines",
    "load_training_baselines",
    "resolve_delayed_labels",
    "run_historical_monitoring_replay",
    "run_synthetic_monitoring_scenario",
]
