# Interface List — Project 06.1
> **Errata (fix pass):** Endpoints below are now implemented as listed (`POST /essays`, `GET /fairness/report`, `GET /agreement/report` added in the fix pass).
> **Errata (fix pass):** Profile names `standard` / `l2_esl` / `dialect` were never shipped: ELLIPSE has no such labels. Actual profiles are MTLD lexical-diversity bands `mtld_above_median` / `mtld_below_median` (plus `unlabelled` for API-submitted essays).

REST API (`/api/v1`):
- `GET /health` — DB status, essays count, active model version, high-stakes disclaimer flag.
- `POST /score` — Score an essay across all rubric dimensions + return top evidence sentences (rejects `< 15` words / blank / oversized with HTTP `422`).
- `POST /essays` — Register anonymized essay (`text_hash` computed via SHA-256) + optional human grader scores (`human_scores`).
- `GET /essays` — Filterable essay & grader console list (`language_profile`, `split`, `limit`).
- `POST /human-scores` — Record human grader score for agreement comparison.
- `POST /adversarial/check` (`F2`) — Run length-padding, filler-repetition, and rare-vocab perturbations on an essay (or batch) and check score-increase tolerance.
- `GET /fairness/report` (`F3`) — Return residual score gaps controlling for human scores across `standard`, `l2_esl`, and `dialect` profiles with **bootstrap 95% CIs**.
- `GET /agreement/report` (`F4`) — Return per-dimension **QWK** and **±1 point agreement share**.
- `POST /train` — Fine-tune multi-task transformer on `train` split & refresh F2/F3/F4 artifacts.
- `GET /evaluation/artifacts/{filename}` — Allowlisted download (`qwk_agreement.png`, `fairness_gaps.png`, `adversarial_deltas.png`, `eval_report.json`).

Web UI (`/`): 4 tabs matching F1–F4 + prominent non-high-stakes banner + **"Test Too-Short Essay (422)"** failure-case button.
