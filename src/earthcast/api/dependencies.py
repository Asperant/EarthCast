"""FastAPI dependency accessors for shared ForecastService, ReplayProvider, and concurrency semaphore."""

from __future__ import annotations

import anyio
from fastapi import Request

from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.serving.config import ServingConfig
from earthcast.serving.predictor import ForecastService
from earthcast.serving.replay import HistoricalReplayProvider


def get_config(request: Request) -> ServingConfig:
    return request.app.state.config


def get_service(request: Request) -> ForecastService:
    return request.app.state.service


def get_replay_provider(request: Request) -> HistoricalReplayProvider:
    return request.app.state.replay_provider


def get_semaphore(request: Request) -> anyio.Semaphore:
    return request.app.state.semaphore


def get_recorder(request: Request) -> MonitoringRecorder | None:
    return getattr(request.app.state, "recorder", None)
