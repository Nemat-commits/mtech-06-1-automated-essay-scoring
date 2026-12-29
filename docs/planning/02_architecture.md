# Architecture — Project 06.1: Automated Essay Scoring
> **Errata (fix pass):** The F3 block compares MTLD-band residual gaps (see 04_interface_list errata); there is no L2/dialect classifier in the shipped system.

**Stage:** Stage 2 | **Date:** 2026-12-29 | **Brief Ref:** pp. 45–46

```mermaid
flowchart TB
    UI["Grader Console & Fairness Dashboard\n(HTML/CSS/JS + self-hosted Chart.js)"]
    API["FastAPI Service (src/api/main.py)"]
    F1["F1: Multi-Task Transformer Scorer\n(Hugging Face encoder + 4 rubric heads + evidence selector)"]
    F2["F2: Adversarial Length & Vocab Controls\n(padding / filler / synonym perturbations + invariance check)"]
    F3["F3: Fairness & Bias Auditor\n(L2 & dialect residual gaps + bootstrap 95% CIs)"]
    F4["F4: Agreement Reporter\n(QWK per dimension + within-1-point share)"]
    DB[("PostgreSQL 16 / SQLite parity\nessays, human_scores, model_scores,\nfairness_reports, adversarial_checks")]
    UI --> API --> F1 & F2 & F3 & F4 --> DB
```

- **Backbone:** Compact CPU-feasible Hugging Face pretrained transformer (`prajjwal1/bert-tiny` or `google/electra-small-discriminator` — selected during setup based on CPU benchmark & 500 MB ZIP constraint) wrapped in a shared PyTorch `nn.Module` with **one linear regression head per rubric dimension** (`content`, `organization`, `evidence`, `language` — or exact ELLIPSE dimensions if downloaded cleanly!).
- **Evidence Extraction:** Leave-one-sentence-out attribution / gradient-free perturbation sensitivity identifies the top 2 sentences contributing most to each rubric dimension score (fast, faithful, deterministic on CPU).
- **Failure Case (Section 16):** Submitting an empty/too-short essay (`< 15` words) or unknown rubric dimension returns HTTP `422 ESSAY_VALIDATION_ERROR` without running inference or inserting corrupt scores.
