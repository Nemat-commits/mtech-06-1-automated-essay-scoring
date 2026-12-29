# F1–F4 Implementation Plan — Project 06.1
> **Errata (fix pass):** Shipped data layer: official ELLIPSE CSV, 6 rubric dimensions (cohesion, syntax, vocabulary, phraseology, grammar, conventions) — not the 4 dimensions sketched here — with a prompt-grouped 635/145/120 split (v2; the original random split leaked prompts and is superseded). Profiles are MTLD bands; see 04 errata.

1. **Data layer:** Fetch official ELLIPSE CSV (or synthetic rubric corpus fallback if unreachable/unlicensed) with explicit `standard`, `l2_esl`, and `dialect` profiles, 4 rubric dimensions (`content`, `organization`, `evidence`, `language`), deterministic 70/15/15 train/val/test split.
2. **F1 (`src/models/rubric_encoder.py`):** PyTorch `nn.Module` wrapping Hugging Face `AutoModel` with mean pooling + dropout + 4 linear heads trained with multi-task `SmoothL1Loss` (+ length-invariant consistency regulariser!). Sentence leave-one-out evidence attribution.
3. **F2 (`src/fairness/adversarial.py`):** Three content-preserving perturbations (`repeat_filler`, `padding_boilerplate`, `rare_vocab_inflation`) measuring Δ score and flagging violations exceeding tolerance.
4. **F3 (`src/fairness/bias_audit.py`):** Residual distribution (`model − human`) per language profile controlling for human-score strata, bootstrap 95% CIs (2,000 resamples), and explicit disparate-impact summary.
5. **F4 (`src/evaluation/agreement.py`):** `cohen_kappa_score(..., weights='quadratic')` per dimension + share within `±1.0` point of human graders + Matplotlib PNG charts.
6. **Tests (Brief Section 9):** Held-out QWK per dimension, length-only tolerance check, fairness gap with CI, evidence attribution presence, HTTP `422` failure case (`< 15` words), privacy `text_hash` check.
7. **Demo Failure Case:** Submit a 3-word essay `"Good essay here."` → live HTTP `422 ESSAY_VALIDATION_ERROR` with minimum word requirement diagnostic.
