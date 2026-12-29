# Database Schema — Project 06.1

Preserves **exact Brief Section 6 table and column names** (p. 45):

| Brief Table | Exact Required Columns | Extended Operational Columns |
| --- | --- | --- |
| `essays` | `id`, `prompt_id`, `text_hash`, `language_profile` | `text_excerpt` (truncated anonymized sample or synthetic essay), `word_count`, `split`, `dialect_marker`, `created_at` |
| `human_scores` | `essay_id`, `grader_id`, `dimension`, `score` | `id`, `created_at` |
| `model_scores` | `essay_id`, `model_version`, `dimension`, `score`, `evidence_json` | `id`, `created_at` |

Additional supporting tables: `adversarial_checks` (`id`, `essay_id`, `model_version`, `perturbation_type`, `dimension`, `base_score`, `perturbed_score`, `delta`, `within_tolerance`, `created_at`), `evaluation_reports` (`run_id`, `model_version`, `agreement_json`, `fairness_json`, `adversarial_json`, `created_at`). Zero student names/emails/PII; SHA-256 `text_hash`.
