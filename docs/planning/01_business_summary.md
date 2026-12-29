# Business Summary — Project 06.1: Automated Essay Scoring with Rubric-Aligned Neural Models and Bias Testing
> **Errata (fix pass):** Fairness auditing in the shipped system compares MTLD lexical-diversity bands, not L2/ESL or dialect groups (ELLIPSE metadata supports no such labels). The L2/dialect framing below is the original business motivation, not a shipped capability.

**Intern:** Nemat Ullah (Intern 06, AI / Machine Learning, Semester 7, COMSATS Abbottabad)  
**Brief Reference:** M-Tech Student Project Book v1.0, pp. 45–46 | **Stage 1 One-Page Summary** | **Date:** 2026-12-29

---

## Who Uses the System
1. **Course instructors & human graders** seeking formative rubric-dimension drafts and evidence sentences before assigning final marks.
2. **Academic quality & fairness reviewers** auditing whether automated scoring penalises second-language (L2) or dialect writing, or rewards empty padding.
3. **Students** receiving dimension-level diagnostic feedback (content, organisation, evidence, language) rather than an opaque single grade.

## The Problem It Solves
Off-the-shelf automated essay scoring models frequently chase surface proxies — essay length and rare vocabulary — rather than argument quality. Worse, they can systematically under-score dialectal and L2 English essays relative to human graders. Deploying such a model unchecked creates unfair penalties and invites gaming by padding text.

## Proposed Solution
- **Rubric-aligned multi-task transformer (`F1`):** Encodes each essay with a pretrained Hugging Face transformer backbone plus one dedicated regression head per rubric dimension trained jointly with multi-task loss, returning sentence-level saliency/evidence highlights alongside scores.
- **Adversarial length & vocabulary controls (`F2`):** Generates paired content-preserving perturbations (repeated filler clauses, empty discourse padding, synonym thesaurus inflation) and enforces tolerance assertions ensuring scores do not rise from padding alone.
- **Fairness & bias auditing (`F3`):** Compares score residual distributions (`model_score − human_score`) across L2/ESL and dialect writing profiles while controlling for human score, reporting mean/median gaps with **bootstrap 95% confidence intervals**.
- **Human-agreement reporting (`F4`):** Computes **Quadratic Weighted Kappa (QWK)** and exact **within-one-point (`±1`) accuracy** per rubric dimension against held-out human scores.

## Mandatory High-Stakes Warning
**This system must NOT be used for high-stakes grading, admissions, scholarships, or pass/fail decisions without independent teacher review.** Automated neural scorers reflect training-set distributions, can fail on creative or non-standard prose, and serve strictly as formative decision-support tools.

## Success Criteria
1. F1–F4 working end-to-end with zero placeholder functions or fake scores.
2. Held-out QWK and `±1` accuracy reported honestly per rubric dimension.
3. Adversarial length-only edits checked against explicit score-increase tolerance.
4. L2/dialect residual score gap reported with 95% bootstrap confidence intervals.
5. Empty/gibberish or oversized essay rejected cleanly with HTTP `422` (failure case).
