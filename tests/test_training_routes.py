from __future__ import annotations

from dataclasses import dataclass
import sys
import types

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient


@dataclass
class FakeJob:
    job_id: str
    status: object
    progress: float
    current_epoch: int
    total_epochs: int
    best_val_loss: float | None
    result_version: str | None
    promoted: bool
    error: str | None
    created_at: str
    started_at: str | None
    completed_at: str | None


class FakeStatus:
    value = "queued"


class FakeTrainingJobManager:
    def __init__(self) -> None:
        self.submitted_configs = []
        self.job = FakeJob(
            job_id="fake-job-001",
            status=FakeStatus(),
            progress=0.0,
            current_epoch=0,
            total_epochs=3,
            best_val_loss=None,
            result_version=None,
            promoted=False,
            error=None,
            created_at="2026-06-03T22:00:00+00:00",
            started_at=None,
            completed_at=None,
        )

    async def submit_job(self, config):
        self.submitted_configs.append(config)
        self.job.total_epochs = config.epochs
        return self.job.job_id

    def get_job(self, job_id):
        if job_id == self.job.job_id:
            return self.job
        return None


def import_training_routes(monkeypatch):
    class DummyMetric:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def labels(self, *args, **kwargs):
            return self

        def inc(self, *args, **kwargs) -> None:
            pass

        def observe(self, *args, **kwargs) -> None:
            pass

    prometheus_stub = types.SimpleNamespace(
        Counter=DummyMetric,
        Gauge=DummyMetric,
        Histogram=DummyMetric,
        make_asgi_app=lambda *args, **kwargs: FastAPI(),
    )
    monkeypatch.setitem(sys.modules, "prometheus_client", prometheus_stub)

    from src.api.routes import training

    return training


@pytest.mark.asyncio
async def test_training_start_compat_alias_uses_real_job_contract(monkeypatch):
    training = import_training_routes(monkeypatch)

    manager = FakeTrainingJobManager()
    monkeypatch.setattr(training, "get_job_manager", lambda: manager)
    app = FastAPI()
    app.include_router(training.compat_router)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/training/start",
            json={
                "data_path": "retraining",
                "epochs": 3,
                "batch_size": 4,
                "mode": "production",
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["job_id"] == "fake-job-001"
        assert body["status"] == "queued"
        assert body["config"]["data_path"] == "retraining"
        assert manager.submitted_configs[0].data_path == "retraining"
        assert manager.submitted_configs[0].epochs == 3

        status_response = await client.get("/training/status/fake-job-001")

        assert status_response.status_code == 200
        status_body = status_response.json()
        assert status_body["job_id"] == "fake-job-001"
        assert status_body["status"] == "queued"
        assert status_body["total_epochs"] == 3


@pytest.mark.asyncio
async def test_root_train_compat_alias_maps_dataset_to_data_path(monkeypatch):
    training = import_training_routes(monkeypatch)

    manager = FakeTrainingJobManager()
    monkeypatch.setattr(training, "get_job_manager", lambda: manager)
    app = FastAPI()
    app.include_router(training.compat_router)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/train",
            json={
                "dataset": "tamandua-prod-v1",
                "epochs": 2,
                "batch_size": 8,
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["job_id"] == "fake-job-001"
        assert body["config"]["data_path"] == "tamandua-prod-v1"
        assert manager.submitted_configs[0].data_path == "tamandua-prod-v1"
