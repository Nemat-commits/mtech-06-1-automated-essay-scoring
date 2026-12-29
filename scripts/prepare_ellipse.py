"""Preprocess official ELLIPSE corpus into a compact, anonymised rubric sample (zero PII).

Source: https://github.com/scrosseye/ELLIPSE-Corpus (Crossley et al., 2023)

Data-integrity contract (fixed in the v1.1 data pass, see README):
  * Split is prompt-grouped: every essay for a given prompt lands in exactly one of
    train/val/test, so no prompt appears in more than one split (no prompt leakage).
  * text_hash and word_count are computed on the exact text stored in the CSV,
    after line-ending normalisation and the 3,500-char storage truncation.
    Rows whose original text exceeded 3,500 chars carry text_truncated=1.
  * language_profile is an honest lexical-diversity band derived from ELLIPSE's
    measured MTLD median (mtld_above_median / mtld_below_median). It is NOT a
    native/non-native or dialect label; ELLIPSE metadata does not support one.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUBRIC_COLS = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
MAX_STORED_CHARS = 3500


def normalize_text(text: str) -> str:
    """Normalise line endings and surrounding whitespace before hashing/storage."""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def assign_prompt_grouped_splits(
    prompts_per_row: list[str], seed: int = 42, sample_size: int = 900
) -> list[str]:
    """Assign each row a split by whole prompt, targeting ~70/15/15 row counts.

    Prompts are shuffled with the fixed seed and greedily assigned to train until
    the train target is reached, then val, then test. Row counts are therefore
    approximate (whole prompts move together) but prompt overlap is impossible.
    The assignment depends only on the ordered prompt list, so it is deterministic.
    """
    rng = np.random.default_rng(seed)
    unique_prompts = sorted(set(prompts_per_row))
    shuffled = list(rng.permutation(unique_prompts))
    counts: dict[str, int] = {p: prompts_per_row.count(p) for p in unique_prompts}

    n = min(sample_size, len(prompts_per_row))
    target_train = int(round(n * 0.70))
    target_val = int(round(n * 0.15))

    split_of: dict[str, str] = {}
    n_train = 0
    n_val = 0
    for prompt in shuffled:
        if n_train < target_train:
            split_of[prompt] = "train"
            n_train += counts[prompt]
        elif n_val < target_val:
            split_of[prompt] = "val"
            n_val += counts[prompt]
        else:
            split_of[prompt] = "test"
    return [split_of[p] for p in prompts_per_row]


def prepare_ellipse(raw_csv: Path, out_dir: Path, sample_size: int = 900, seed: int = 42) -> dict[str, object]:
    sha = hashlib.sha256(raw_csv.read_bytes()).hexdigest().upper()
    df = pd.read_csv(raw_csv)
    df = df.dropna(subset=["full_text"] + RUBRIC_COLS).copy()
    orig_rows = len(df)

    sub = df.sample(n=min(sample_size, len(df)), random_state=seed).reset_index(drop=True)
    prompt_per_row = [str(p).strip() for p in sub["prompt"].tolist()]
    sub["split"] = assign_prompt_grouped_splits(prompt_per_row, seed=seed, sample_size=len(sub))

    # Honest lexical-diversity band from ELLIPSE's measured MTLD median.
    mtld_med = float(sub["MTLD"].median())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "ellipse_sample_anon.csv"

    fields = [
        "id",
        "prompt_id",
        "text_hash",
        "language_profile",
        "word_count",
        "text_truncated",
        "split",
        "full_text",
    ] + [c.lower() for c in RUBRIC_COLS]
    seen_hashes: set[str] = set()
    kept = 0
    prof_counts: dict[str, int] = {}
    truncated_count = 0

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for idx, row in sub.iterrows():
            normalized = normalize_text(str(row["full_text"]))
            stored_text = normalized[:MAX_STORED_CHARS]
            truncated = len(normalized) > MAX_STORED_CHARS
            # Hash and word count describe the stored text exactly.
            t_hash = hashlib.sha256(stored_text.encode("utf-8")).hexdigest()
            if t_hash in seen_hashes:
                continue
            seen_hashes.add(t_hash)
            mtld_val = float(row["MTLD"]) if pd.notna(row["MTLD"]) else mtld_med
            profile = "mtld_above_median" if mtld_val >= mtld_med else "mtld_below_median"
            prof_counts[profile] = prof_counts.get(profile, 0) + 1
            truncated_count += int(truncated)
            rec = {
                "id": f"ESS-{idx + 1:04d}",
                "prompt_id": str(row.get("prompt", "unknown")).strip()[:40],
                "text_hash": t_hash,
                "language_profile": profile,
                "word_count": len(stored_text.split()),
                "text_truncated": int(truncated),
                "split": str(row["split"]),
                "full_text": stored_text,
            }
            for col in RUBRIC_COLS:
                rec[col.lower()] = float(row[col])
            w.writerow(rec)
            kept += 1

    split_counts = {s: int((sub["split"] == s).sum()) for s in ("train", "val", "test")}
    prov = {
        "source_name": "ELLIPSE Corpus (English Language Learner Insight, Proficiency and Skills Evaluation)",
        "source_url": "https://github.com/scrosseye/ELLIPSE-Corpus/raw/main/ELLIPSE_Final_github_train.csv",
        "raw_sha256": sha,
        "original_rows": orig_rows,
        "sample_rows_kept": kept,
        "dimensions": [c.lower() for c in RUBRIC_COLS],
        "score_scale": "1.0 to 5.0 (0.5 increments, human-rated)",
        "split_counts": split_counts,
        "split_method": (
            "Prompt-grouped deterministic split (seed=42): all essays sharing a prompt are "
            "assigned to a single split, targeting ~70/15/15 row counts. No prompt appears "
            "in more than one split."
        ),
        "truncated_rows": truncated_count,
        "text_storage_note": (
            "Stored full_text is line-ending-normalised and truncated to 3500 chars where "
            "necessary (text_truncated=1). text_hash and word_count are computed on the "
            "stored text, so they verify exactly against the CSV."
        ),
        "language_profile_counts": prof_counts,
        "profile_note": (
            "Derived strictly from ELLIPSE's measured MTLD median split "
            "(mtld_above_median / mtld_below_median). This is a lexical-diversity band, "
            "NOT a native/non-native or dialect label; ELLIPSE metadata does not support "
            "such labels and none are fabricated. Surface-feature counterfactuals are run "
            "separately in src/fairness (see AESService surface-feature probe)."
        ),
        "citation": "Crossley et al. (2023), ELLIPSE Corpus, GitHub scrosseye/ELLIPSE-Corpus.",
    }
    (out_dir / "ellipse_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw/ELLIPSE_Final_github_train.csv"))
    p.add_argument("--out", type=Path, default=Path("data/sample"))
    p.add_argument("--sample-size", type=int, default=900)
    args = p.parse_args()
    print(json.dumps(prepare_ellipse(args.raw, args.out, sample_size=args.sample_size), indent=2))


if __name__ == "__main__":
    main()
