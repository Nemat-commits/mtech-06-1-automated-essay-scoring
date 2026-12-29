"""F3: Bias & fairness testing controlling for human scores with bootstrap 95% CIs."""

from __future__ import annotations

from typing import Any

import numpy as np


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    if values.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    mean_obs = float(np.mean(values))
    if values.size == 1:
        return round(mean_obs, 4), round(mean_obs, 4), round(mean_obs, 4)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    boot_means = np.mean(values[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(mean_obs, 4), round(float(lo), 4), round(float(hi), 4)


def audit_fairness_gaps(
    human_scores: np.ndarray,
    model_scores: np.ndarray,
    profiles: list[str],
    dimensions: list[str],
    reference_profile: str = "standard",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare residual distributions (model_score - human_score) across language profiles.

    Controlling for human score removes confounding from true essay proficiency differences:
    a negative gap vs. reference means the model systematically under-scores that group
    relative to human graders receiving identical scores.
    """
    residuals = model_scores - human_scores  # shape (N, D)
    prof_arr = np.asarray(profiles)
    unique_profiles = sorted(set(profiles))
    if reference_profile not in unique_profiles and unique_profiles:
        reference_profile = unique_profiles[0]

    # Mean residual per group per dimension + gap vs reference with bootstrap 95% CI.
    group_stats: dict[str, Any] = {}
    for prof in unique_profiles:
        mask = prof_arr == prof
        n = int(np.sum(mask))
        dim_res: dict[str, Any] = {}
        for d_i, dim in enumerate(dimensions):
            vals = residuals[mask, d_i]
            m, lo, hi = _bootstrap_ci(vals, n_boot=n_boot, seed=seed + d_i)
            dim_res[dim] = {"mean_residual": m, "ci_low": lo, "ci_high": hi, "std": round(float(np.std(vals)), 4) if vals.size else 0.0}
        group_stats[prof] = {"count": n, "dimensions": dim_res}

    rng = np.random.default_rng(seed)
    ref_mask = prof_arr == reference_profile
    gaps_vs_ref: dict[str, Any] = {}
    for prof in unique_profiles:
        if prof == reference_profile:
            continue
        grp_mask = prof_arr == prof
        gaps_dim: dict[str, Any] = {}
        for d_i, dim in enumerate(dimensions):
            ref_v = residuals[ref_mask, d_i]
            grp_v = residuals[grp_mask, d_i]
            if ref_v.size == 0 or grp_v.size == 0:
                gaps_dim[dim] = {"gap": 0.0, "ci_low": 0.0, "ci_high": 0.0, "significant_penalty": False}
                continue
            obs_gap = float(np.mean(grp_v) - np.mean(ref_v))
            ri = rng.integers(0, ref_v.size, size=(n_boot, ref_v.size))
            gi = rng.integers(0, grp_v.size, size=(n_boot, grp_v.size))
            boot_diff = np.mean(grp_v[gi], axis=1) - np.mean(ref_v[ri], axis=1)
            lo, hi = np.percentile(boot_diff, [2.5, 97.5])
            gaps_dim[dim] = {
                "gap": round(obs_gap, 4),
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "significant_penalty": bool(hi < 0.0),
            }
        gaps_vs_ref[prof] = gaps_dim

    return {
        "reference_profile": reference_profile,
        "bootstrap_resamples": n_boot,
        "group_residuals": group_stats,
        "gaps_vs_reference": gaps_vs_ref,
        "note": "Residuals = model_score - human_score (controls for human-assigned quality). Negative gap = under-scoring relative to reference profile.",
    }
