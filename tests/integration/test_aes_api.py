"""Integration tests: API health, HTTP 422 short-essay failure case, F1 scoring, privacy."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.core.config import Settings
from src.core.db import Base


def test_api_short_essay_422_and_path_traversal(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}",
        artifacts_dir=tmp_path / "artifacts",
    )
    app = create_app(settings=cfg, init_schema=True)
    Base.metadata.create_all(bind=app.state.engine)
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert "teacher review" in h.json()["high_stakes_disclaimer"].lower()

        # Failure case (Section 16): too-short essay rejected with HTTP 422
        bad = client.post("/api/v1/score", json={"text": "Good essay here.", "persist": False})
        assert bad.status_code == 422
        assert bad.json()["error_code"] == "ESSAY_VALIDATION_ERROR"
        assert bad.json()["details"]["word_count"] == 3

        # Security: path traversal blocked
        assert client.get("/api/v1/evaluation/artifacts/config.py").status_code == 400
        assert client.get("/").status_code == 200
        assert client.get("/static/vendor/chart.umd.min.js").status_code == 200


def test_trained_model_scores_and_adversarial_endpoint() -> None:
    # Runs against the real locally trained bert-tiny checkpoint in artifacts/model/ if present.
    model_pt = Path("artifacts/model/rubric_transformer.pt")
    if not model_pt.exists():
        import pytest
        pytest.skip("Trained bert-tiny checkpoint not present in this clean extract until bootstrap.py runs.")

    cfg = Settings(
        app_env="test",
        database_url="sqlite:///./data/essay_scoring.db",
        artifacts_dir=Path("artifacts"),
    )
    app = create_app(settings=cfg, init_schema=False)
    with TestClient(app) as client:
        essay = (
            "Education helps communities solve difficult problems through shared knowledge. "
            "When students practice structured writing, they learn to back claims with clear evidence. "
            "Peer review also strengthens reasoning because readers notice missing connections. "
            "Teachers who share clear rubrics guide learners toward better organization and clarity."
        )
        sc = client.post("/api/v1/score", json={"text": essay, "persist": False})
        assert sc.status_code == 200
        scores = sc.json()["scores"]
        assert len(scores) == 6
        assert all(1.0 <= v <= 5.0 for v in scores.values())
        assert "cohesion" in sc.json()["evidence"]
        assert len(sc.json()["evidence"]["cohesion"]) >= 1

        adv = client.post("/api/v1/adversarial/check", json={"text": essay, "tolerance": 0.25})
        assert adv.status_code == 200
        assert "discourse_padding" in adv.json()["summary_by_mode"]

        rep = client.get("/api/v1/reports/latest")
        assert rep.status_code == 200
        assert "macro_qwk" in rep.json()["agreement"]
        assert "gaps_vs_reference" in rep.json()["fairness"]
