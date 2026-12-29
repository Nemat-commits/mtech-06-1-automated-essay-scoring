"""FastAPI app for Project 06.1 (rubric essay scoring & bias testing)."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select, text
from sqlalchemy.orm import Session

from src.core.config import Settings, get_settings
from src.core.db import Base, build_engine, create_session_factory
from src.core.db_models import Essay, EvaluationReport, HumanScore
from src.core.errors import AppError, ResourceNotFoundError
from src.core.security import safe_artifact_path
from src.fairness.adversarial import evaluate_adversarial_controls
from src.services.aes_service import AESService

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


class ScoreRequest(BaseModel):
    # Schema-level bound rejects absurd payloads before any service work;
    # the service additionally enforces 15..2000 words.
    text: str = Field(max_length=50000)
    prompt_id: str = Field(default="ad_hoc", max_length=40)
    language_profile: str = Field(default="unlabelled", max_length=32)
    persist: bool = True


class HumanScoreRequest(BaseModel):
    essay_id: str
    grader_id: str = Field(min_length=2, max_length=40)
    dimension: Literal[
        "cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"
    ]
    score: float = Field(ge=1.0, le=5.0)


class TrainRequest(BaseModel):
    epochs: int = Field(default=4, ge=1, le=12)
    batch_size: int = Field(default=16, ge=4, le=64)
    tolerance: float = Field(default=0.25, ge=0.05, le=1.0)


class AdversarialCheckRequest(BaseModel):
    text: str = Field(max_length=50000)
    tolerance: float = Field(default=0.25, ge=0.05, le=1.0)


def create_app(
    settings: Settings | None = None, *, init_schema: bool = False
) -> FastAPI:
    cfg = settings or get_settings()
    engine = build_engine(cfg.database_url)
    factory = create_session_factory(engine)
    svc = AESService(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if init_schema:
            Base.metadata.create_all(bind=engine)
        with factory() as db:
            svc.load_if_available(db)
        yield
        engine.dispose()

    app = FastAPI(title=cfg.app_name, version=cfg.app_version, lifespan=lifespan)
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = factory
    app.state.service = svc

    def get_db() -> Any:
        db = factory()
        try:
            yield db
        finally:
            db.close()

    @app.exception_handler(AppError)
    async def _app_err(_r: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.middleware("http")
    async def _sec(req: Request, call_next: Any) -> Any:
        resp = await call_next(req)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    @app.get("/api/v1/health")
    def health(db: Session = Depends(get_db)) -> dict[str, Any]:
        db.execute(text("SELECT 1"))
        latest = db.scalar(
            select(EvaluationReport)
            .order_by(desc(EvaluationReport.created_at))
            .limit(1)
        )
        return {
            "status": "ok",
            "db_connected": True,
            "essays_count": int(db.scalar(select(func.count(Essay.id))) or 0),
            "human_scores_count": int(
                db.scalar(select(func.count(HumanScore.id))) or 0
            ),
            "model_version": latest.model_version if latest else None,
            "high_stakes_disclaimer": "Formative support only; requires teacher review for high-stakes decisions.",
        }

    @app.post("/api/v1/score")
    def score(payload: ScoreRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
        return svc.score_essay(
            db,
            payload.text,
            payload.prompt_id,
            payload.language_profile,
            persist=payload.persist,
        )

    @app.post("/api/v1/human-scores", status_code=201)
    def add_human_score(
        payload: HumanScoreRequest, db: Session = Depends(get_db)
    ) -> dict[str, Any]:
        if not db.get(Essay, payload.essay_id):
            raise ResourceNotFoundError(f"Essay '{payload.essay_id}' not found.")
        hs = HumanScore(
            essay_id=payload.essay_id,
            grader_id=payload.grader_id,
            dimension=payload.dimension,
            score=payload.score,
        )
        db.add(hs)
        db.commit()
        return {
            "id": hs.id,
            "essay_id": hs.essay_id,
            "dimension": hs.dimension,
            "score": hs.score,
        }

    @app.get("/api/v1/essays")
    def list_essays(
        split: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        stmt = select(Essay)
        if split:
            stmt = stmt.where(Essay.split == split)
        rows = db.scalars(stmt.order_by(Essay.id).limit(limit)).all()
        return {
            "essays": [
                {
                    "id": e.id,
                    "prompt_id": e.prompt_id,
                    "text_hash": e.text_hash[:16],
                    "language_profile": e.language_profile,
                    "word_count": e.word_count,
                    "split": e.split,
                    "excerpt": e.text_excerpt[:240],
                }
                for e in rows
            ]
        }

    @app.post("/api/v1/adversarial/check")
    def adv_check(
        payload: AdversarialCheckRequest, db: Session = Depends(get_db)
    ) -> dict[str, Any]:
        svc.validate_essay_text(payload.text)
        _ver, bundle = svc.ensure_loaded(db)
        return evaluate_adversarial_controls(
            bundle,
            [{"id": f"CHK-{uuid.uuid4().hex[:6]}", "text": payload.text}],
            tolerance=payload.tolerance,
        )

    @app.post("/api/v1/train")
    def train(payload: TrainRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
        return svc.train_and_evaluate(
            db,
            epochs=payload.epochs,
            batch_size=payload.batch_size,
            tolerance=payload.tolerance,
        )

    @app.post("/api/v1/essays", status_code=201)
    def create_essay(
        payload: ScoreRequest, db: Session = Depends(get_db)
    ) -> dict[str, Any]:
        """Persist an essay without scoring (idempotent on SHA-256 text hash)."""
        return svc.create_essay(
            db, payload.text, payload.prompt_id, payload.language_profile
        )

    def _load_latest_report_dict(db: Session) -> dict[str, Any]:
        p = cfg.artifacts_dir / "eval_report.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        row = db.scalar(
            select(EvaluationReport)
            .order_by(desc(EvaluationReport.created_at))
            .limit(1)
        )
        if not row:
            raise ResourceNotFoundError("No evaluation report generated yet.")
        return {
            "run_id": row.run_id,
            "model_version": row.model_version,
            "agreement": row.agreement_json,
            "fairness": row.fairness_json,
            "adversarial": row.adversarial_json,
        }

    @app.get("/api/v1/reports/latest")
    def latest_report(db: Session = Depends(get_db)) -> dict[str, Any]:
        return _load_latest_report_dict(db)

    @app.get("/api/v1/agreement/report")
    def agreement_report(db: Session = Depends(get_db)) -> dict[str, Any]:
        rep = _load_latest_report_dict(db)
        out: dict[str, Any] = {
            "run_id": rep.get("run_id"),
            "model_version": rep.get("model_version"),
            "agreement": rep.get("agreement"),
        }
        if "baselines" in rep:
            out["baselines"] = rep["baselines"]
        if "evaluation_warnings" in rep:
            out["evaluation_warnings"] = rep["evaluation_warnings"]
        return out

    @app.get("/api/v1/fairness/report")
    def fairness_report(db: Session = Depends(get_db)) -> dict[str, Any]:
        rep = _load_latest_report_dict(db)
        return {
            "run_id": rep.get("run_id"),
            "model_version": rep.get("model_version"),
            "fairness": rep.get("fairness"),
        }

    @app.get("/api/v1/evaluation/artifacts/{filename}")
    def artifact(filename: str) -> FileResponse:
        target = safe_artifact_path(cfg.artifacts_dir, filename)
        if not target.exists():
            raise ResourceNotFoundError(f"Artifact '{filename}' missing.")
        return FileResponse(target, filename=target.name)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
