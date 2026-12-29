# Demonstration Video Script — Project 06.1 (5–8 Min)

**Order:** `F1 → F2 → F3 → F4 → HTTP 422 Failure Case → Tests`

| Time | Segment | Screen Action | Talking Points |
| --- | --- | --- | --- |
| `0:00–0:45` | Intro & High-Stakes Warning | Tab 1 (`http://localhost:8000`) highlighting mandatory orange disclaimer banner | Intern 06 (Nemat Ullah), why neural AES can chase length/vocab proxies and score unevenly across writing profiles (this project audits MTLD lexical-diversity bands — ELLIPSE has no L2/dialect labels — not language background), why human review is mandatory. |
| `0:45–1:55` | **F1 Multi-Task Rubric Scorer** | Paste sample essay, click **Score Essay**, show 6 rubric dimension scores + leave-one-sentence-out evidence sentences | Pretrained Hugging Face `prajjwal1/bert-tiny` encoder + 6 dedicated linear regression heads trained with multi-task SmoothL1 loss on official ELLIPSE human-scored essays. |
| `1:55–3:05` | **F2 Length/Vocab Controls** | Tab 2: run perturbation check on current essay; show `discourse_padding`, `repeat_filler`, `rare_vocab_inflation` Δ chart vs `+0.25` tolerance | Paired adversarial consistency update + honest pass-rate & max-delta reporting. |
| `3:05–4:20` | **F3 Fairness Testing** | Tab 3: inspect residual gap (`model − human`) 95% bootstrap CI chart + counterfactual surface-feature probe delta (4 regex edits; a surface-sensitivity check, not a dialect simulation) | Controlling for human-assigned scores prevents confounding true proficiency with model bias. |
| `4:20–5:30` | **F4 Agreement Reporting** | Tab 4: inspect held-out QWK & within-`±1.0` point table + exported PNG charts | Honest per-dimension QWK on CPU-trained compact model vs. full-scale DeBERTa cloud potential. |
| `5:30–6:10` | **Failure Case (Mandatory)** | Tab 1: click **Test Too-Short Failure (422)** (`"Good essay here."`) | Live HTTP `422 ESSAY_VALIDATION_ERROR`, `word_count: 3 < 15`, zero corrupt scores saved. |
| `6:10–6:50` | Tests & Wrap | Terminal running `pytest` + summary | Honest AI disclosure, ELLIPSE citation, Docker unverified note if pre-Docker. |
