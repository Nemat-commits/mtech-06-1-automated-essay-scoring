"""Idempotent bootstrap: migrate -> seed ELLIPSE sample -> train bert-tiny multi-task model -> evaluate F2/F3/F4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_ellipse import prepare_ellipse  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.db import build_engine, create_session_factory  # noqa: E402
from src.services.aes_service import AESService  # noqa: E402


def main() -> None:
    cfg = get_settings()
    if not (cfg.data_sample_dir / "ellipse_sample_anon.csv").exists() and (Path("data/raw/ELLIPSE_Final_github_train.csv")).exists():
        prepare_ellipse(Path("data/raw/ELLIPSE_Final_github_train.csv"), cfg.data_sample_dir, sample_size=900)

    ac = Config(str(ROOT / "alembic.ini"))
    ac.set_main_option("script_location", str(ROOT / "alembic"))
    ac.set_main_option("sqlalchemy.url", cfg.database_url)
    command.upgrade(ac, "head")

    engine = build_engine(cfg.database_url)
    factory = create_session_factory(engine)
    svc = AESService(cfg)
    with factory() as db:
        seed = svc.seed_from_csv(db)
        model_note = "checkpoint-loaded"
        report: dict[str, object] = {}
        if not svc.load_if_available(db):
            try:
                report = svc.train_and_evaluate(db, epochs=5, batch_size=16, tolerance=0.25)
                model_note = "trained"
            except Exception as exc:  # e.g. Hugging Face hub unreachable in offline sandboxes
                model_note = f"training-failed: {type(exc).__name__}: {exc}"
                print(
                    "WARNING: checkpoint training failed; the API will serve data/endpoints "
                    "but POST /api/v1/score will return 503 MODEL_NOT_READY until a checkpoint "
                    f"exists under artifacts/model/. Cause: {model_note}",
                    file=sys.stderr,
                )
    engine.dispose()
    summary = {"seed": seed, "model_status": model_note}
    if report:
        summary["train_summary"] = {k: report[k] for k in ("model_version", "train_count", "test_count", "agreement", "baselines", "adversarial") if k in report}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
