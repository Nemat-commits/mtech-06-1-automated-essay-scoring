"""Generate 10-12 page Technical Document PDF for Project 06.1 (ReportLab)."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PRIMARY = colors.HexColor("#4A3F78")
INK = colors.HexColor("#1F2933")
MUTED = colors.HexColor("#52606D")
BORDER = colors.HexColor("#CBD2D9")
SURFACE = colors.HexColor("#FAF8F4")


def _esc(s: str) -> str:
    # Unescape first so pre-escaped entities in source strings (&amp;) are not
    # double-escaped; intentional <b> markup is restored after escaping.
    t = html.unescape(str(s))
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        t.replace("&lt;b&gt;", "<b>")
        .replace("&lt;/b&gt;", "</b>")
        .replace("\n", "<br/>")
    )


def _tbl(data: list[list[str]], widths: list[float], fs: float = 7.7) -> Table:
    hs = ParagraphStyle(
        "th",
        fontName="Helvetica-Bold",
        fontSize=fs,
        leading=fs + 2.4,
        textColor=colors.white,
    )
    cs = ParagraphStyle(
        "td", fontName="Helvetica", fontSize=fs, leading=fs + 2.6, textColor=INK
    )
    rows = [
        [Paragraph(_esc(v), hs if ri == 0 else cs) for v in r]
        for ri, r in enumerate(data)
    ]
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SURFACE]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def _hf(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    w, h = A4
    if doc.page > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(1.8 * cm, h - 1.45 * cm, w - 1.8 * cm, h - 1.45 * cm)
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            1.8 * cm,
            h - 1.25 * cm,
            "Project 06.1 — Automated Essay Scoring with Rubric-Aligned Neural Models & Bias Testing",
        )
        canvas.drawRightString(w - 1.8 * cm, h - 1.25 * cm, "Intern 06: Nemat Ullah")
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.8 * cm, 1.35 * cm, w - 1.8 * cm, 1.35 * cm)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        1.8 * cm,
        0.9 * cm,
        "M-Tech Production & Marketing — Training + Internship Program 2026, Batch 2",
    )
    canvas.drawRightString(w - 1.8 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pytest-summary", required=True)
    ap.add_argument("--env-note", required=True)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("docs/tech_doc/Project_06.1_Technical_Document.pdf"),
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    rep = json.loads((root / "artifacts/eval_report.json").read_text(encoding="utf-8"))
    prov = json.loads(
        (root / "data/sample/ellipse_provenance.json").read_text(encoding="utf-8")
    )
    ag = rep["agreement"]
    fa = rep["fairness"]
    ad = rep["adversarial"]

    base = getSampleStyleSheet()
    k = ParagraphStyle(
        "k",
        parent=base["Normal"],
        fontSize=8.5,
        textColor=PRIMARY,
        fontName="Helvetica-Bold",
        spaceAfter=4,
    )
    ti = ParagraphStyle(
        "t",
        parent=base["Title"],
        fontSize=22,
        textColor=INK,
        fontName="Helvetica-Bold",
        leading=27,
        alignment=0,
        spaceAfter=10,
    )
    su = ParagraphStyle(
        "su",
        parent=base["Normal"],
        fontSize=11,
        textColor=MUTED,
        leading=15,
        spaceAfter=14,
    )
    h1 = ParagraphStyle(
        "h1",
        parent=base["Heading1"],
        fontSize=14.2,
        textColor=PRIMARY,
        fontName="Helvetica-Bold",
        spaceBefore=8,
        spaceAfter=6,
    )
    h2 = ParagraphStyle(
        "h2",
        parent=base["Heading2"],
        fontSize=10.5,
        textColor=INK,
        fontName="Helvetica-Bold",
        spaceBefore=6,
        spaceAfter=4,
    )
    bd = ParagraphStyle(
        "b",
        parent=base["Normal"],
        fontSize=9.1,
        textColor=INK,
        leading=13,
        spaceAfter=5,
    )
    cap = ParagraphStyle(
        "cap",
        parent=base["Normal"],
        fontSize=8,
        textColor=MUTED,
        fontName="Helvetica-Oblique",
        alignment=1,
        spaceBefore=3,
    )
    cw = A4[0] - 3.6 * cm
    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(args.out),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.9 * cm,
        bottomMargin=1.8 * cm,
        title="Project 06.1 Technical Document — Nemat Ullah",
        author="Nemat Ullah (Intern 06)",
        subject="Automated Essay Scoring with Rubric-Aligned Neural Models and Bias Testing",
    )

    s: list[Any] = [
        Spacer(1, 2.0 * cm),
        Paragraph(
            "M-TECH PRODUCTION &amp; MARKETING · TRAINING + INTERNSHIP PROGRAM 2026, BATCH 2",
            k,
        ),
        Paragraph(
            "Automated Essay Scoring with Rubric-Aligned Neural Models and Bias Testing",
            ti,
        ),
        Paragraph(
            "Technical Design, Robustness, Fairness Audit &amp; Risk Document — Project 06.1 (Level 4, AI / Machine Learning)",
            su,
        ),
        _tbl(
            [
                ["Field", "Value"],
                ["Intern", "Nemat Ullah (Intern 06 — Individual Work)"],
                [
                    "Campus",
                    "COMSATS University Islamabad, Abbottabad Campus (Semester 7)",
                ],
                ["Brief Reference", "M-Tech Student Project Book v1.0, Pages 45–46"],
                [
                    "Backbone",
                    f"{rep['backbone']} (PyTorch CPU + 6 rubric regression heads)",
                ],
                [
                    "Dataset",
                    f"ELLIPSE Corpus sample ({prov['sample_rows_kept']} real human-scored essays, 6 dimensions)",
                ],
                ["Pytest Suite", args.pytest_summary],
            ],
            [4.4 * cm, cw - 4.4 * cm],
            8.5,
        ),
        Spacer(1, 0.8 * cm),
        Paragraph(
            "<b>MANDATORY HIGH-STAKES USE STATEMENT (Brief Section 8):</b> This system must <b>NOT</b> be used for high-stakes grading, admissions, scholarships, or pass/fail decisions without independent teacher review. Neural essay scorers reflect corpus biases and serve strictly as formative feedback aids.",
            bd,
        ),
        PageBreak(),
        Paragraph("1. Context, Problem &amp; Functional Requirements", h1),
        Paragraph(
            "Automated essay scoring speeds up feedback but often exploits superficial proxies — essay length and rare vocabulary — and can penalise writers unevenly across language-background profiles (ELLIPSE carries no dialect or native-status labels, so this project audits measured MTLD lexical-diversity bands instead of inventing such labels). This project aligns a pretrained transformer directly to six analytic rubric dimensions, tests robustness to content-free padding, measures subgroup residual gaps with bootstrap 95% confidence intervals, and reports Quadratic Weighted Kappa (QWK) and ±1.0-point agreement against real human graders.",
            bd,
        ),
        _tbl(
            [
                ["ID", "Function", "Implementation", "DB Tables", "Verification"],
                [
                    "F1",
                    "Rubric-aligned multi-task transformer",
                    "src/models/rubric_encoder.py",
                    "essays, model_scores",
                    "6 regression heads + LOO evidence",
                ],
                [
                    "F2",
                    "Length &amp; vocabulary controls",
                    "src/fairness/adversarial.py",
                    "adversarial_checks",
                    "3 perturbations + tolerance check",
                ],
                [
                    "F3",
                    "Fairness testing (MTLD profile gaps + surface probe)",
                    "src/fairness/bias_audit.py",
                    "evaluation_reports",
                    "Residual gap + 2,000 bootstrap CIs",
                ],
                [
                    "F4",
                    "Agreement reporting",
                    "src/evaluation/agreement.py",
                    "human_scores, model_scores",
                    "Per-dimension QWK &amp; ±1.0 share",
                ],
            ],
            [1.0 * cm, 4.0 * cm, 4.3 * cm, 3.3 * cm, cw - 12.6 * cm],
            7.5,
        ),
        PageBreak(),
        Paragraph("2. Architecture &amp; Evidence Attribution", h1),
        Paragraph(
            "FastAPI serves both the REST API (/api/v1/*) and a 4-tab offline-ready Grader Console (/). Essays are tokenized up to 512 tokens (the bert-tiny positional limit; an earlier 256-token default truncated the tail of the median-length essay) through Hugging Face AutoModel (prajjwal1/bert-tiny, 2 layers, hidden size 128), mean-pooled across valid tokens, passed through dropout (0.15), and routed to 6 independent linear regression heads trained jointly with multi-task SmoothL1Loss(beta=0.5). An adversarial consistency update penalises score increases on filler-padded pairs directly during training.",
            bd,
        ),
        Paragraph(
            "Sentence-level evidence uses leave-one-sentence-out ablation: up to 40 sentences are probed — all of them for typical essays, or evenly strided across the whole essay when there are more — and the drop in predicted dimension score quantifies each contribution. The API returns an evidence_coverage object (total vs probed sentences) so coverage is never implicit. The UI displays the top 2 sentences per rubric dimension.",
            bd,
        ),
        PageBreak(),
        Paragraph("3. Database Schema (Exact Brief Tables)", h1),
        _tbl(
            [
                ["Table", "Required Columns (Bold) &amp; Extras", "Purpose"],
                [
                    "essays*",
                    "<b>id, prompt_id, text_hash, language_profile</b>, text_excerpt, word_count, split, created_at",
                    "SHA-256 text_hash deduplicates essays; zero student names/emails.",
                ],
                [
                    "human_scores*",
                    "<b>essay_id, grader_id, dimension, score</b>, id, created_at",
                    "Stores ELLIPSE human panel scores (1.0–5.0) &amp; ad-hoc grader entries.",
                ],
                [
                    "model_scores*",
                    "<b>essay_id, model_version, dimension, score, evidence_json</b>, id, created_at",
                    "Model predictions + leave-one-sentence-out evidence JSON.",
                ],
                [
                    "adversarial_checks",
                    "essay_id, model_version, perturbation_type, dimension, base_score, perturbed_score, delta, within_tolerance",
                    "Tracks F2 length/vocab inflation checks.",
                ],
                [
                    "evaluation_reports",
                    "run_id, model_version, agreement_json, fairness_json, adversarial_json",
                    "Audit history for F3/F4 evaluations.",
                ],
            ],
            [3.2 * cm, 7.2 * cm, cw - 10.4 * cm],
            7.6,
        ),
        PageBreak(),
        Paragraph("4. API List &amp; Failure Case Contract", h1),
        _tbl(
            [
                ["Method", "Endpoint", "Description", "Errors"],
                [
                    "GET",
                    "/api/v1/health",
                    "DB status, counts, model version, high-stakes disclaimer.",
                    "—",
                ],
                [
                    "POST",
                    "/api/v1/score",
                    "Scores essay across 6 dimensions + LOO evidence sentences.",
                    "422/503",
                ],
                [
                    "POST",
                    "/api/v1/human-scores",
                    "Logs human grader mark for agreement tracking.",
                    "404/422",
                ],
                [
                    "GET",
                    "/api/v1/essays",
                    "Lists anonymized essays filtered by split.",
                    "422",
                ],
                [
                    "POST",
                    "/api/v1/essays",
                    "Persists an essay without scoring (idempotent on text hash).",
                    "422",
                ],
                [
                    "GET",
                    "/api/v1/agreement/report",
                    "Latest F4 agreement incl. trivial baselines.",
                    "404",
                ],
                [
                    "GET",
                    "/api/v1/fairness/report",
                    "Latest F3 fairness audit (MTLD profile gaps + CIs).",
                    "404",
                ],
                [
                    "POST",
                    "/api/v1/adversarial/check",
                    "Runs F2 perturbations on submitted text vs. tolerance.",
                    "422/503",
                ],
                [
                    "POST",
                    "/api/v1/train",
                    "Trains multi-task transformer &amp; refreshes F2/F3/F4 report.",
                    "404",
                ],
                [
                    "GET",
                    "/api/v1/reports/latest",
                    "Returns QWK, fairness CIs &amp; adversarial summary JSON.",
                    "404",
                ],
                [
                    "GET",
                    "/api/v1/evaluation/artifacts/{f}",
                    "Allowlisted PNG/JSON download (blocks traversal).",
                    "400/404",
                ],
            ],
            [1.6 * cm, 5.0 * cm, cw - 8.3 * cm, 1.7 * cm],
            7.6,
        ),
        Spacer(1, 0.3 * cm),
        Paragraph(
            "<b>Failure Case (Section 16):</b> Submitting 'Good essay here.' (3 words &lt; 15 min) returns HTTP 422 ESSAY_VALIDATION_ERROR with word_count=3 and min_words=15, running no inference and writing zero rows.",
            bd,
        ),
        PageBreak(),
        Paragraph("5. Dataset Provenance (ELLIPSE Corpus)", h1),
        _tbl(
            [
                ["Field", "Value"],
                ["Official Source", prov["source_url"]],
                ["Raw File SHA-256", prov["raw_sha256"]],
                [
                    "Original / Sample Kept",
                    f"{prov['original_rows']} → {prov['sample_rows_kept']} real human-scored essays (70/15/15 split)",
                ],
                ["Rubric Scale", prov["score_scale"]],
                ["Splits", str(prov["split_counts"])],
                ["Split Method", prov.get("split_method", "n/a")],
                ["Text Storage", prov.get("text_storage_note", "n/a")],
                ["Language Profile Note", prov["profile_note"]],
                ["Citation", prov["citation"]],
            ],
            [4.2 * cm, cw - 4.2 * cm],
            7.7,
        ),
        PageBreak(),
        Paragraph(
            "6. F4 — Human Agreement Results (Legacy v1 Run — Superseded Split)", h1
        ),
        Paragraph(
            f"Macro QWK = <b>{ag['macro_qwk']}</b> | Macro Within ±1.0 Point = <b>{ag['macro_within_1_point'] * 100:.1f}%</b> (n={rep['test_count']} held-out essays, {rep['backbone']} CPU-trained 5 epochs).",
            bd,
        ),
        Paragraph(
            "<b>Honest-baseline warning:</b> the table below is the legacy v1 run on a random split in which 43 of 44 prompts appeared in multiple splits. On that same v1 test split, a constant 3.0 predictor scored within-±1 = 96.4% (MAE 0.467) versus the model's 87.6% (MAE 0.510) — the trivial baseline beat the model on within-±1 accuracy; the model's only edge was QWK &gt; 0 (constants have QWK 0). The dataset has since been regenerated with a prompt-grouped v2 split (635/145/120, zero prompt overlap; text_hash/word_count now verify exactly). Current v2 baselines, recomputed on the v2 test split, are: train-mean within-±1 = <b>"
            + f"{rep.get('baselines', {}).get('train_mean', {}).get('agreement', {}).get('macro_within_1_point', 0) * 100:.1f}%"
            + "</b> and constant-3.0 within-±1 = <b>"
            + f"{rep.get('baselines', {}).get('scale_midpoint', {}).get('agreement', {}).get('macro_within_1_point', 0) * 100:.1f}%"
            + "</b>. Any retrained model must beat these numbers to claim skill; v2 model metrics require retraining (no checkpoint ships in the ZIP).",
            bd,
        ),
        _tbl(
            [["Dimension", "QWK", "Within ±1.0", "Within ±0.5", "MAE", "RMSE", "N"]]
            + [
                [
                    d.title(),
                    str(v["qwk"]),
                    f"{v['within_1_point'] * 100:.1f}%",
                    f"{v['within_0_5_point'] * 100:.1f}%",
                    str(v["mae"]),
                    str(v["rmse"]),
                    str(v["n"]),
                ]
                for d, v in ag["per_dimension"].items()
            ],
            [
                3.0 * cm,
                2.0 * cm,
                2.3 * cm,
                2.3 * cm,
                2.0 * cm,
                2.0 * cm,
                cw - 13.6 * cm,
            ],
            7.9,
        ),
        Spacer(1, 0.35 * cm),
        Image(str(root / "artifacts/qwk_agreement.png"), width=cw, height=cw * 0.42),
        Paragraph(
            "Figure 1: Held-out QWK and within-±1.0-point agreement per ELLIPSE rubric dimension.",
            cap,
        ),
        PageBreak(),
        Paragraph("7. F2 — Adversarial Length &amp; Rare-Vocabulary Controls", h1),
        _tbl(
            [
                [
                    "Perturbation Mode",
                    "Mean Δ",
                    "Max Δ",
                    "Pass Rate (≤+0.25)",
                    "Violations / Total",
                ]
            ]
            + [
                [
                    m,
                    str(v["mean_delta_overall"]),
                    str(v["max_delta_overall"]),
                    f"{v['pass_rate'] * 100:.1f}%",
                    f"{v['violations']} / {v['total_comparisons']}",
                ]
                for m, v in ad["summary_by_mode"].items()
            ],
            [4.2 * cm, 2.2 * cm, 2.2 * cm, 3.0 * cm, cw - 11.6 * cm],
            7.9,
        ),
        Spacer(1, 0.35 * cm),
        Image(
            str(root / "artifacts/adversarial_deltas.png"),
            width=cw * 0.95,
            height=cw * 0.42,
        ),
        Paragraph(
            "Figure 2: Score changes under content-free padding, repetition, and thesaurus swaps relative to +0.25 tolerance.",
            cap,
        ),
        PageBreak(),
        Paragraph("8. F3 — Fairness &amp; Bias Audit (Bootstrap 95% CIs)", h1),
        Paragraph(
            f"Reference profile: <b>{fa['reference_profile']}</b> | Bootstrap resamples: <b>{fa['bootstrap_resamples']}</b> | Counterfactual surface-feature probe (4 regex edits; not a dialect simulation) overall mean Δ = <b>{(fa.get('counterfactual_surface_probe') or fa.get('counterfactual_dialect_probe', {}))['overall_mean_delta']}</b> (n={(fa.get('counterfactual_surface_probe') or fa.get('counterfactual_dialect_probe', {}))['n_pairs']} matched pairs). Profile labels in this legacy table use superseded v1 names; current code uses mtld_above_median / mtld_below_median.",
            bd,
        ),
        _tbl(
            [
                [
                    "Profile vs. Ref",
                    "Dimension",
                    "Gap (model−human)",
                    "95% CI Low",
                    "95% CI High",
                    "Sig. Penalty?",
                ]
            ]
            + [
                [
                    prof,
                    d.title(),
                    str(v["gap"]),
                    str(v["ci_low"]),
                    str(v["ci_high"]),
                    "YES" if v["significant_penalty"] else "NO",
                ]
                for prof, dims_d in fa["gaps_vs_reference"].items()
                for d, v in dims_d.items()
            ],
            [3.5 * cm, 2.5 * cm, 2.8 * cm, 2.2 * cm, 2.2 * cm, cw - 13.2 * cm],
            7.5,
        ),
        Spacer(1, 0.3 * cm),
        Image(str(root / "artifacts/fairness_gaps.png"), width=cw, height=cw * 0.42),
        Paragraph(
            "Figure 3: Residual score gaps vs. reference profile with 95% bootstrap confidence intervals.",
            cap,
        ),
        PageBreak(),
        Paragraph("9. Technology Choices, Decision Log &amp; Risks", h1),
        _tbl(
            [
                ["ADR", "Decision", "Rationale"],
                [
                    "ADR-001",
                    "prajjwal1/bert-tiny CPU backbone",
                    "No CUDA GPU locally (AMD RX 6600 XT); fast CPU fine-tuning &amp; reproducible real transformer architecture. Production GPU deployments can swap HF_MODEL_NAME=microsoft/deberta-v3-small via env var.",
                ],
                [
                    "ADR-002",
                    "Multi-task SmoothL1Loss (6 heads)",
                    "Matches ELLIPSE 6 rubric traits; Huber loss resists outlier rater noise.",
                ],
                [
                    "ADR-003",
                    "In-loop adversarial consistency",
                    "Penalises relu(padded − base)² directly during training to curb length gaming.",
                ],
                [
                    "ADR-004",
                    "Bootstrap 95% CI on residuals",
                    "Controls for human score so true proficiency differences aren't misread as bias.",
                ],
                [
                    "ADR-005",
                    "Honest ELLIPSE MTLD profile + counterfactual probe",
                    "Avoids fabricating native/non-native labels absent from ELLIPSE metadata.",
                ],
                [
                    "ADR-006",
                    "High-stakes prohibition banner",
                    "Mandatory Brief Section 8 requirement enforced in UI, API, README &amp; PDF.",
                ],
            ],
            [1.7 * cm, 4.4 * cm, cw - 6.1 * cm],
            7.6,
        ),
        Spacer(1, 0.3 * cm),
        Paragraph(f"<b>Verification Status:</b> {args.env_note}", bd),
        PageBreak(),
        Paragraph("10. Ethics, Safety, High-Stakes Statement &amp; AI Disclosure", h1),
        Paragraph(
            "<b>Why This System Must NOT Be Used for High-Stakes Decisions Without Teacher Review:</b> Automated essay scoring models optimize statistical agreement on historical rubric scores. They do not truly understand novel reasoning, factual accuracy, creative voice, or cultural nuance. As demonstrated in this project's own F2 and F3 audits, residual gaps across writing profiles and sensitivity to surface phrasing persist even with compact multi-task encoders. Any grading, placement, or admissions decision requires an accountable human educator reviewing the full essay alongside diagnostic rubric evidence.",
            bd,
        ),
        Spacer(1, 0.25 * cm),
        Paragraph("AI Usage Disclosure (Part 4 p. 6 &amp; Part 5 Item 4 p. 7)", h2),
        _tbl(
            [
                [
                    "Component",
                    "AI-Assisted Parts",
                    "Verification",
                    "Intern Defense Note",
                ],
                [
                    "src/models/rubric_encoder.py",
                    "Multi-task HF PyTorch module & LOO evidence",
                    "Legacy CPU training run (v1 split); v2 retrain required",
                    "Explain mean pooling + SmoothL1 + LOO.",
                ],
                [
                    "src/fairness/*",
                    "Adversarial perturbations & bootstrap CI audit",
                    "pytest unit tests + F2/F3 charts",
                    "Explain residual gap vs. raw score gap.",
                ],
                [
                    "src/evaluation/agreement.py",
                    "QWK, ±1 share & Matplotlib figures",
                    "pytest exactness check + visual review",
                    "Discuss compact bert-tiny vs. DeBERTa trade-off.",
                ],
                [
                    "src/api, src/web, scripts",
                    "FastAPI, offline UI, PDF builder, ELLIPSE prep",
                    "pytest + HTTP 422 check",
                    "Demo F1->F4 + 422 live.",
                ],
                [
                    "Dockerfile / Compose",
                    "PG16 + FastAPI Compose YAML",
                    "NOT YET RUN locally",
                    "Run on Docker host before v1.0 tag.",
                ],
            ],
            [3.7 * cm, 4.2 * cm, 3.6 * cm, cw - 11.5 * cm],
            7.4,
        ),
        Spacer(1, 0.35 * cm),
        Paragraph(
            "GitHub and LinkedIn publishing remain on <b>HOLD</b> pending Nemat Ullah's explicit approval.",
            bd,
        ),
    ]

    doc.build(s, onFirstPage=_hf, onLaterPages=_hf)
    print(f"PDF built: {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
