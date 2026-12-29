# README — Project 06.1: Automated Essay Scoring with Rubric-Aligned Neural Models & Bias Testing

**Intern:** Nemat Ullah (Intern 06 — AI / Machine Learning, Semester 7, COMSATS Abbottabad)  
**Brief:** `M-Tech_Intern_Projects_Book_FINAL.pdf` v1.0, pp. 45–46

> **Mandatory High-Stakes Warning:** This system must **NOT** be used for high-stakes grading, admissions, scholarships, or pass/fail decisions without independent human teacher review.

## Quick Start (Docker Compose Primary)

```bash
cp .env.example .env
docker compose up --build
```

> **Verification Honesty Note:** Docker/WSL2 is **not** runnable on the initial Windows development PC (BIOS `SVM Mode` disabled, non-elevated shell, reboot required). **`docker compose up --build` is NOT yet verified locally.**

## Local Non-Docker Run (Verified on Windows Python 3.11.9 CPU)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
$env:DATABASE_URL = "sqlite:///./data/essay_scoring.db"
python scripts/bootstrap.py
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (offline-ready UI with self-hosted Chart.js).

## Dataset Provenance

Uses a compact anonymised 900-essay sample (`data/sample/ellipse_sample_anon.csv`) derived from the official **ELLIPSE Corpus** (`ELLIPSE_Final_github_train.csv`, SHA-256 `782344E99668A3FF508D7410C0EB6E36DA70F3B28F81C96E367F1CA04924B06C`, Crossley et al. 2023) with 6 human-rated analytic dimensions (`1.0–5.0`). Raw source stays in gitignored `data/raw/`.

## Tests & Packaging

```powershell
.\.venv\Scripts\python.exe -m pytest -v --cov=src --cov-report=term-missing
.\.venv\Scripts\python.exe scripts\package_zip.py --ref HEAD --out dist\06.1-automated-essay-scoring-candidate.zip
```
*(Note: in a fresh clean-extract ZIP without running `bootstrap.py`, the live-checkpoint integration test skips cleanly with a clear message; unit tests and API `422` validation tests always execute.)*
