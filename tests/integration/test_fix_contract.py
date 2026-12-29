"""Contract tests for the 06.1 fix pass: new endpoints, bounds, excerpt storage, constraints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from src.api.main import create_app
from src.core.config import Settings
from src.core.db_models import Essay, HumanScore
from src.services.aes_service import AESService

ESSAY_30W = " ".join(["education"] * 30)


@pytest.fixture()
def client(tmp_path: Path):
    cfg = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}",
        artifacts_dir=tmp_path / "artifacts",
    )
    app = create_app(settings=cfg, init_schema=True)
    with TestClient(app) as c:
        yield c, app, cfg


def test_post_essays_creates_and_is_idempotent(client) -> None:
    c, _app, _cfg = client
    r1 = c.post("/api/v1/essays", json={"text": ESSAY_30W, "prompt_id": "p1"})
    assert r1.status_code == 201
    body = r1.json()
    assert body["created"] is True
    assert body["word_count"] == 30

    r2 = c.post("/api/v1/essays", json={"text": ESSAY_30W, "prompt_id": "p1"})
    assert r2.status_code == 201
    assert r2.json()["id"] == body["id"]
    assert r2.json()["created"] is False

    listed = c.get("/api/v1/essays?split=inference").json()["essays"]
    assert [e["id"] for e in listed] == [body["id"]]


def test_post_essays_short_text_422(client) -> None:
    c, _app, _cfg = client
    r = c.post("/api/v1/essays", json={"text": "too short"})
    assert r.status_code == 422
    assert r.json()["error_code"] == "ESSAY_VALIDATION_ERROR"


def test_score_schema_bound_and_model_not_ready(client) -> None:
    c, _app, _cfg = client
    # Schema-level max_length rejects before service validation.
    huge = c.post("/api/v1/score", json={"text": "a " * 26000, "persist": False})
    assert huge.status_code == 422
    # Valid essay, but no checkpoint in this fresh DB -> explicit 503.
    r = c.post("/api/v1/score", json={"text": ESSAY_30W, "persist": False})
    assert r.status_code == 503
    assert r.json()["error_code"] == "MODEL_NOT_READY"


def test_agreement_and_fairness_reports(client, tmp_path: Path) -> None:
    c, _app, cfg = client
    assert c.get("/api/v1/agreement/report").status_code == 404
    assert c.get("/api/v1/fairness/report").status_code == 404

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.artifacts_dir / "eval_report.json").write_text(
        json.dumps(
            {
                "run_id": "eval-test",
                "model_version": "bert-tiny-test",
                "agreement": {"macro_qwk": 0.1},
                "fairness": {"reference_profile": "mtld_above_median"},
                "baselines": {"scale_midpoint": {"agreement": {"macro_within_1_point": 0.9}}},
                "evaluation_warnings": ["test warning"],
            }
        ),
        encoding="utf-8",
    )
    ag = c.get("/api/v1/agreement/report")
    assert ag.status_code == 200
    assert ag.json()["baselines"]["scale_midpoint"]["agreement"]["macro_within_1_point"] == 0.9
    assert ag.json()["evaluation_warnings"] == ["test warning"]

    fa = c.get("/api/v1/fairness/report")
    assert fa.status_code == 200
    assert fa.json()["fairness"]["reference_profile"] == "mtld_above_median"


def test_seed_excerpt_capped_and_full_text_stored(client) -> None:
    _c, app, cfg = client
    svc = AESService(cfg)
    factory = app.state.session_factory
    with factory() as db:
        result = svc.seed_from_csv(db)
        assert result["essays"] == 900
        rows = db.query(Essay).all()
        assert all(len(e.text_excerpt) <= 500 for e in rows)
        long_rows = [e for e in rows if len(e.full_text) > 500]
        assert long_rows, "expected the truncated-to-3500 essays to exceed the excerpt cap"
        for e in long_rows:
            assert e.text_excerpt == e.full_text[:500]


def test_db_check_constraints_reject_out_of_range_scores(client) -> None:
    _c, app, _cfg = client
    factory = app.state.session_factory
    with factory() as db:
        db.add(
            Essay(
                id="ESS-TEST1",
                prompt_id="p",
                text_hash="0" * 64,
                language_profile="unlabelled",
                text_excerpt="x",
                full_text="x",
                word_count=1,
                split="inference",
            )
        )
        db.commit()
        db.add(HumanScore(essay_id="ESS-TEST1", grader_id="g1", dimension="cohesion", score=99.0))
        with pytest.raises(IntegrityError):
            db.commit()
