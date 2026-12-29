"""F4: Quadratic Weighted Kappa (QWK), within-1-point accuracy & diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, mean_absolute_error


def compute_agreement_report(
    human_scores: np.ndarray,
    model_scores: np.ndarray,
    dimensions: list[str],
    min_score: int = 1,
    max_score: int = 5,
) -> dict[str, Any]:
    """Compute QWK (on rounded 0.5 or integer rubric levels) and within-1-point share."""
    per_dim: dict[str, Any] = {}
    qwks: list[float] = []
    w1s: list[float] = []
    for d_i, dim in enumerate(dimensions):
        h_raw = human_scores[:, d_i]
        m_raw = model_scores[:, d_i]
        h_int = np.clip(np.rint(h_raw), min_score, max_score).astype(int)
        m_int = np.clip(np.rint(m_raw), min_score, max_score).astype(int)
        # Handle constant edge case cleanly without NaN.
        if len(set(h_int.tolist()) | set(m_int.tolist())) < 2:
            qwk = 1.0 if np.array_equal(h_int, m_int) else 0.0
        else:
            qwk = float(cohen_kappa_score(h_int, m_int, weights="quadratic"))
        within_1 = float(np.mean(np.abs(m_raw - h_raw) <= 1.0))
        exact_half = float(np.mean(np.abs(m_raw - h_raw) <= 0.5))
        mae = float(mean_absolute_error(h_raw, m_raw))
        rmse = float(np.sqrt(np.mean(np.square(m_raw - h_raw))))
        qwks.append(qwk)
        w1s.append(within_1)
        per_dim[dim] = {
            "qwk": round(qwk, 4),
            "within_1_point": round(within_1, 4),
            "within_0_5_point": round(exact_half, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "n": int(len(h_raw)),
        }
    return {
        "macro_qwk": round(float(np.mean(qwks)), 4) if qwks else 0.0,
        "macro_within_1_point": round(float(np.mean(w1s)), 4) if w1s else 0.0,
        "per_dimension": per_dim,
    }


def compute_baseline_report(
    human_scores: np.ndarray,
    train_scores: np.ndarray,
    dimensions: list[str],
    min_score: int = 1,
    max_score: int = 5,
) -> dict[str, Any]:
    """Trivial-baseline agreement so model quality is never reported in a vacuum.

    Baselines (computed on the same held-out human scores):
      * train_mean: per-dimension mean of the *train* human scores, predicted for everyone.
      * scale_midpoint: the constant 3.0 (midpoint of the 1-5 rubric) for everyone.
    A constant predictor has QWK 0 by construction when human scores vary; its
    within-1-point share and MAE are the honest yardsticks a model must beat.
    """
    midpoint = (min_score + max_score) / 2.0
    train_mean_vec = (
        np.asarray(train_scores, dtype=float).mean(axis=0)
        if len(train_scores)
        else np.full(len(dimensions), midpoint)
    )
    baselines = {
        "train_mean": {
            "description": "Per-dimension train-set human mean predicted for every test essay.",
            "constant_per_dimension": {
                dim: round(float(train_mean_vec[i]), 4)
                for i, dim in enumerate(dimensions)
            },
            "agreement": compute_agreement_report(
                human_scores,
                np.tile(train_mean_vec, (len(human_scores), 1)),
                dimensions,
                min_score=min_score,
                max_score=max_score,
            ),
        },
        "scale_midpoint": {
            "description": f"Constant {midpoint} (rubric scale midpoint) predicted for every test essay.",
            "constant": midpoint,
            "agreement": compute_agreement_report(
                human_scores,
                np.full_like(np.asarray(human_scores, dtype=float), midpoint),
                dimensions,
                min_score=min_score,
                max_score=max_score,
            ),
        },
    }
    return baselines


def render_all_plots(
    agreement: dict[str, Any],
    fairness: dict[str, Any],
    adversarial: dict[str, Any],
    artifacts_dir: Path,
) -> dict[str, str]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    dims = list(agreement["per_dimension"].keys())

    # 1. QWK & within-1-point chart
    fig, ax = plt.subplots(figsize=(9.5, 4.1), dpi=160)
    fig.patch.set_facecolor("#FAF9F6")
    ax.set_facecolor("#FFFFFF")
    x = np.arange(len(dims))
    w = 0.35
    qwks = [agreement["per_dimension"][d]["qwk"] for d in dims]
    w1s = [agreement["per_dimension"][d]["within_1_point"] for d in dims]
    ax.bar(x - w / 2, qwks, w, color="#4A3F78", label="Quadratic Weighted Kappa (QWK)")
    ax.bar(x + w / 2, w1s, w, color="#1D5C4B", label="Within ±1.0 Point Share")
    ax.set_xticks(x)
    ax.set_xticklabels([d.title() for d in dims], fontsize=8.8)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Score / Share")
    ax.grid(axis="y", linestyle=":", color="#CBD2D9")
    ax.set_title(
        "F4 — Held-Out Human Agreement per Rubric Dimension",
        fontweight="bold",
        color="#102A43",
    )
    for i in range(len(dims)):
        ax.text(
            i - w / 2,
            max(0.02, qwks[i] + 0.02),
            f"{qwks[i]:.2f}",
            ha="center",
            fontsize=7.4,
        )
        ax.text(
            i + w / 2, w1s[i] + 0.02, f"{w1s[i] * 100:.0f}%", ha="center", fontsize=7.4
        )
    # Legend below the axes so it can never obscure the bars.
    ax.legend(
        fontsize=8.2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=False,
    )
    plt.tight_layout()
    p1 = artifacts_dir / "qwk_agreement.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    # 2. Fairness residual gaps with 95% bootstrap CIs
    fig, ax = plt.subplots(figsize=(9.5, 4.1), dpi=160)
    fig.patch.set_facecolor("#FAF9F6")
    ax.set_facecolor("#FFFFFF")
    gaps = fairness["gaps_vs_reference"]
    profs = list(gaps.keys())
    colors = ["#C47D18", "#B0413E", "#2F6690"]
    width = 0.7 / max(len(profs), 1)
    for pi, prof in enumerate(profs):
        means = [gaps[prof][d]["gap"] for d in dims]
        lo = [means[di] - gaps[prof][d]["ci_low"] for di, d in enumerate(dims)]
        hi = [gaps[prof][d]["ci_high"] - means[di] for di, d in enumerate(dims)]
        pos = x + (pi - (len(profs) - 1) / 2) * width
        ax.bar(
            pos,
            means,
            width,
            yerr=[lo, hi],
            capsize=3,
            color=colors[pi % len(colors)],
            label=f"{prof} vs. {fairness['reference_profile']} (95% CI)",
        )
    ax.axhline(0.0, color="#102A43", linewidth=1.1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([d.title() for d in dims], fontsize=8.8)
    ax.set_ylabel("Residual Gap (model − human)")
    ax.set_title(
        "F3 — Score Gaps vs. Reference Profile (Controlling for Human Score)",
        fontweight="bold",
        color="#102A43",
    )
    ax.grid(axis="y", linestyle=":", color="#CBD2D9")
    ax.legend(fontsize=8.0)
    plt.tight_layout()
    p2 = artifacts_dir / "fairness_gaps.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    # 3. Adversarial length/vocab delta chart
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=160)
    fig.patch.set_facecolor("#FAF9F6")
    ax.set_facecolor("#FFFFFF")
    modes = list(adversarial["summary_by_mode"].keys())
    mx = np.arange(len(modes))
    mean_d = [adversarial["summary_by_mode"][m]["mean_delta_overall"] for m in modes]
    max_d = [adversarial["summary_by_mode"][m]["max_delta_overall"] for m in modes]
    ax.bar(mx - 0.18, mean_d, 0.34, color="#1D5C4B", label="Mean Score Δ")
    ax.bar(mx + 0.18, max_d, 0.34, color="#C47D18", label="Max Score Δ")
    ax.axhline(
        adversarial["tolerance"],
        color="#B0413E",
        linestyle="--",
        linewidth=1.4,
        label=f"Tolerance (+{adversarial['tolerance']})",
    )
    ax.axhline(0.0, color="#102A43", linewidth=0.9)
    ax.set_xticks(mx)
    ax.set_xticklabels([m.replace("_", "\n") for m in modes], fontsize=8.5)
    ax.set_ylabel("Perturbed − Base Score (Rubric Pts)")
    ax.set_title(
        "F2 — Adversarial Length & Rare-Vocabulary Score Deltas",
        fontweight="bold",
        color="#102A43",
    )
    ax.grid(axis="y", linestyle=":", color="#CBD2D9")
    ax.legend(fontsize=8.0)
    plt.tight_layout()
    p3 = artifacts_dir / "adversarial_deltas.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)

    return {"qwk_png": p1.name, "fairness_png": p2.name, "adversarial_png": p3.name}
