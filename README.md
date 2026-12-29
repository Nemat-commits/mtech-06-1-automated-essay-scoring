# README — Project 06.1: Automated Essay Scoring with Rubric-Aligned Neural Models & Bias Testing

**Intern:** Nemat Ullah (Intern 06 — AI / Machine Learning, Semester 7, COMSATS Abbottabad)
**Brief:** `M-Tech_Intern_Projects_Book_FINAL.pdf` v1.0, pp. 45–46

> **Mandatory High-Stakes Warning:** This system must **NOT** be used for high-stakes grading, admissions, scholarships, or pass/fail decisions without independent human teacher review.

> **Honest status after the fix pass (read this before quoting any number):**
> the originally shipped model evaluation was on a random split with prompt
> leakage, and on that split a constant-3.0 predictor beat the model on
> within-±1 accuracy. The dataset has been regenerated with a prompt-grouped
> split and the evaluation now always reports trivial baselines next to model
> metrics. Legacy numbers are kept in `artifacts/eval_report.json` under
> `evaluation_warnings` so nobody mistakes them for current held-out results.
> Details in **Metrics — read this first** below.

## Quick Start (Docker Compose Primary)

```bash
cp .env.example .env
docker compose up --build
```

> **Verification Honesty Note:** Docker/WSL2 is **not** runnable on the initial Windows development PC (BIOS `SVM Mode` disabled, non-elevated shell, reboot required). **`docker compose up --build` is NOT yet verified.** The compose/Dockerfile are reviewed and the YAML parses, but treat the Docker path as unexecuted until someone runs it on a Docker host. CI (`.github/workflows/tests.yml`) runs the Python test suite only; it does not build containers.

## Local Non-Docker Run

Verified on Linux (Python 3.11, fix branch) and previously on Windows Python 3.11.9 CPU by the author:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
export DATABASE_URL="sqlite:///./data/essay_scoring.db"   # PowerShell: $env:DATABASE_URL = "sqlite:///./data/essay_scoring.db"
python scripts/bootstrap.py
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (offline-ready UI with self-hosted Chart.js).

**What bootstrap does:** runs the Alembic migration, seeds the 900-essay ELLIPSE sample, then trains the bert-tiny checkpoint (`artifacts/model/`, gitignored — **no checkpoint ships in the repo or ZIP**). Training downloads `prajjwal1/bert-tiny` from Hugging Face Hub; if the hub is unreachable, bootstrap now prints a loud WARNING and exits 0 with `model_status` explaining the failure. Until a checkpoint exists, `POST /api/v1/score` and `POST /api/v1/adversarial/check` return **503 `MODEL_NOT_READY`** — that is intentional, not a crash.

## Metrics — read this first

Model quality on the shipped sample is **weak**, and this README will not pretend otherwise.

**Legacy v1 run (superseded random split, 630/135/135 — 43 of 44 prompts leaked across splits):**

| Predictor | Macro QWK | Within ±1.0 | MAE |
|---|---|---|---|
| bert-tiny multi-task (legacy checkpoint) | 0.1223 | 87.65% | 0.510 |
| Constant 3.0 | 0.000 (by construction) | **96.42%** | **0.467** |
| Per-dimension train mean | 0.000 (by construction) | 87.65% | 0.484 |

The legacy model lost to predicting "3.0" for everything on within-±1 accuracy and MAE. Its only edge was QWK > 0.

**Current v2 split (prompt-grouped, 635/145/120, zero prompt overlap) — baselines recomputed; model metrics require retraining:**

| Predictor | Macro QWK | Within ±1.0 | MAE |
|---|---|---|---|
| Per-dimension train mean | 0.000 | 90.69% | 0.466 |
| Constant 3.0 (scale midpoint) | 0.000 | **97.92%** | **0.453** |

Any retrained model must beat these baselines before claiming skill.
`POST /api/v1/train` now writes `baselines` and `model_beats_*_within_1` flags
into every report, and `GET /api/v1/agreement/report` exposes them.

## Dataset Provenance & Integrity

Uses a compact anonymised 900-essay sample (`data/sample/ellipse_sample_anon.csv`) derived from the official **ELLIPSE Corpus** (`ELLIPSE_Final_github_train.csv`, SHA-256 `782344E99668A3FF508D7410C0EB6E36DA70F3B28F81C96E367F1CA04924B06C`, Crossley et al. 2023) with 6 human-rated analytic dimensions (`1.0–5.0`). Raw source stays in gitignored `data/raw/`; regenerate with `python scripts/prepare_ellipse.py --raw <path>`.

Integrity guarantees (enforced by `tests/unit/test_data_integrity.py` against the shipped CSV):

- **Prompt-grouped split:** all essays for one prompt are in a single split (v1 leaked 43/44 prompts; v2 leaks 0).
- **`text_hash` and `word_count` verify exactly** against the stored `full_text` (v1 computed them pre-truncation on a different string — 108 hash and 96 word-count mismatches).
- 97 essays exceeded the 3,500-char storage cap; they carry `text_truncated=1`. Hash/counts describe the stored (truncated) text.
- `language_profile` is an **MTLD lexical-diversity band** (`mtld_above_median` / `mtld_below_median`, 450/450). It is **not** a native/L2/dialect label — ELLIPSE metadata does not support one and none is fabricated.

## API (actual routes)

| Method | Endpoint | Notes |
|---|---|---|
| GET | `/api/v1/health` | DB status, counts, model version, disclaimer |
| POST | `/api/v1/score` | 6-dimension scores + LOO evidence + `evidence_coverage`. 422 (15–2000 words; schema caps text at 50,000 chars) / 503 if no checkpoint |
| POST | `/api/v1/essays` | Persist an essay without scoring; idempotent on SHA-256 text hash |
| GET | `/api/v1/essays` | List essays (optional `?split=`, `limit` ≤ 100) |
| POST | `/api/v1/human-scores` | Log a human grader mark (score 1.0–5.0 enforced by schema + DB constraint) |
| POST | `/api/v1/adversarial/check` | F2 length/vocab perturbations vs tolerance |
| POST | `/api/v1/train` | Train + full F2/F3/F4 report incl. baselines |
| GET | `/api/v1/reports/latest` | Latest full evaluation report JSON |
| GET | `/api/v1/agreement/report` | Latest F4 agreement + baselines + warnings |
| GET | `/api/v1/fairness/report` | Latest F3 fairness audit |
| GET | `/api/v1/evaluation/artifacts/{filename}` | Allowlisted artifact download (traversal-proof) |

## Known Limitations (do not oversell this system)

- **No trained checkpoint ships.** Fresh clone/ZIP scores nothing until bootstrap/train downloads bert-tiny from Hugging Face and trains. Training/inference with a real checkpoint was **not** re-verified in the fix sandbox (no Hugging Face access); the checkpoint-independent test suite is green.
- **Model skill is unproven on the clean split** — see Metrics. The v1 checkpoint evaluation is retained only as a flagged historical record.
- **F3 profiles are MTLD bands, not language background.** Residual-gap audits compare lexical-diversity halves, *not* native vs L2 writers. The counterfactual probe applies **4 regex surface substitutions** (e.g. "there are" → "there is"); it measures surface sensitivity only and is **not** a dialect simulation, despite its pre-fix name.
- **Evidence is capped:** leave-one-sentence-out probes at most 40 sentences, evenly strided across the essay; `evidence_coverage` reports total vs probed so this is explicit, never silent.
- **Sequence length 512 tokens** (bert-tiny positional limit). Essays longer than ~500 words still have their tails truncated by the tokenizer.
- **No authentication anywhere.** All endpoints are open; this is a local formative-demo API. Do not expose it to a network. Compose defaults use `POSTGRES_PASSWORD=changeme` for local demos — change it before any shared deployment.
- **Dependency note:** `transformers` was bumped 4.57.6 → 5.27.1 (fixes 6 published advisories; import + test-suite verified, live HF training path unverified in sandbox). `pillow` 13.0.0 (transitive via matplotlib) has one published CVE (ImageMath integer divide FPE) with **no fixed release on PyPI yet**; this app never calls `ImageMath`, so exposure is via crafted-image handling paths we do not use. Re-audit after upgrades.

## Tests & Packaging

```bash
python -m pytest -v --cov=src --cov-report=term-missing
python scripts/package_zip.py --ref HEAD --out dist/06.1-automated-essay-scoring-candidate.zip
ruff check src scripts tests
```

Fix-branch results (Linux, Python 3.11): **18 passed, 1 skipped, coverage 66%**, ruff clean.
The single skip is the live-checkpoint integration test — skipped because no
checkpoint ships in a clean extract (see above); it runs automatically once
`bootstrap.py` has trained locally. CI runs the same suite on every push/PR
(`.github/workflows/tests.yml`); Docker is not covered by CI.

*(Note: in a fresh clean-extract ZIP without running `bootstrap.py`, the live-checkpoint integration test skips cleanly with a clear message; unit tests and API `422` validation tests always execute.)*
