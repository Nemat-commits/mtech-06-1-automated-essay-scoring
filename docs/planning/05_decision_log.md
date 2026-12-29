# Decision Log (ADRs) — Project 06.1
> **Errata (fix pass):** ADR-004 profiles shipped as MTLD bands (`mtld_above_median` reference vs `mtld_below_median`), not `standard`/`l2_esl`/`dialect`. Residual-gap + bootstrap-CI method is as recorded.

- **ADR-001 (Backbone):** Select compact Hugging Face pretrained encoder (`google/electra-small-discriminator` ~14M params or `distilroberta-base` — checked via CPU timing) rather than DeBERTa-large because this PC has no CUDA GPU (AMD RX 6600 XT) and ZIP must stay `< 500 MB`.
- **ADR-002 (Multi-Task Loss):** Weighted sum of per-dimension `SmoothL1Loss` (Huber) across independent linear regression heads sharing the transformer pooled representation + optional length-consistency penalty during fine-tuning.
- **ADR-003 (Adversarial Length Control):** Explicit paired perturbation tests (`repeat_filler`, `discourse_padding`, `rare_vocab_swap`) checking `delta <= tolerance` (default `0.25` rubric points on 1–5/1–6 scale) + honest failure rate reporting if any sample exceeds tolerance.
- **ADR-004 (Fairness Metric):** Control for human scores by analysing **score residuals (`model − human`)** across `standard`, `l2_esl`, and `dialect` profiles with 2,000-resample **bootstrap 95% confidence intervals** (paired/stratified by human score bucket).
- **ADR-005 (Dataset Strategy):** Prefer official open-licensed **ELLIPSE corpus** (if accessible) OR clearly disclosed synthetic rubric-scored + controlled L2/dialect perturbation corpus (never fabricate human scores — disclose exact provenance!).
- **ADR-006 (Evidence Extraction):** Leave-one-sentence-out score drop attribution (faithful, model-agnostic, fast on CPU).
- **ADR-007 (High-Stakes Guardrail):** Prominent UI, API, README, and PDF warning stating system is NOT for high-stakes grading without teacher review.
- **ADR-008 (Offline Chart.js UI & PG/SQLite Parity):** Same clean pattern as `06.2`/`06.4`; Docker Compose unverified locally until BIOS SVM + admin + reboot.
