"""White-box representation geometry, linear probes vs. TF-IDF, sparse SwiGLU profiling, and causal ablation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


def _unit_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.zeros_like(vec, dtype=np.float64)
    return (vec / norm).astype(np.float64)


def compute_mass_mean_direction(h_pos: np.ndarray, h_neg: np.ndarray) -> np.ndarray:
    """Compute unit-normalized difference-in-means direction `mean(h_pos) - mean(h_neg)`."""
    pos = np.asarray(h_pos, dtype=np.float64)
    neg = np.asarray(h_neg, dtype=np.float64)
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching d_model; got {pos.shape} and {neg.shape}")
    return _unit_normalize(pos.mean(axis=0) - neg.mean(axis=0))


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors."""
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    denom = float(np.linalg.norm(u64) * np.linalg.norm(v64))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(u64, v64) / denom, -1.0, 1.0))


def bootstrap_direction_cosine(
    h_pos_a: np.ndarray,
    h_neg_a: np.ndarray,
    h_pos_b: np.ndarray,
    h_neg_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Scenario-clustered 95% bootstrap CI for cosine similarity of two paired mass-mean directions."""
    pos_a = np.asarray(h_pos_a, dtype=np.float64)
    neg_a = np.asarray(h_neg_a, dtype=np.float64)
    pos_b = np.asarray(h_pos_b, dtype=np.float64)
    neg_b = np.asarray(h_neg_b, dtype=np.float64)
    n = pos_a.shape[0]
    if not (neg_a.shape[0] == pos_b.shape[0] == neg_b.shape[0] == n):
        raise ValueError("All four activation matrices must share the same paired scenario count N.")

    diff_a = pos_a - neg_a
    diff_b = pos_b - neg_b
    est = cosine_similarity(diff_a.mean(axis=0), diff_b.mean(axis=0))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_a = diff_a[idx].mean(axis=1)
    boot_b = diff_b[idx].mean(axis=1)
    dots = np.sum(boot_a * boot_b, axis=1)
    norms = np.linalg.norm(boot_a, axis=1) * np.linalg.norm(boot_b, axis=1)
    boots = np.where(norms > 1e-12, np.clip(dots / np.maximum(norms, 1e-12), -1.0, 1.0), 0.0)
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    return {
        "estimate": round(float(est), 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "n_scenarios": int(n),
    }


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (Kornblith et al., 2019) in [0, 1]."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if x64.ndim != 2 or y64.ndim != 2 or x64.shape[0] != y64.shape[0]:
        raise ValueError(f"Expected 2D arrays with matching sample count; got {x64.shape} and {y64.shape}")
    xc = x64 - x64.mean(axis=0, keepdims=True)
    yc = y64 - y64.mean(axis=0, keepdims=True)
    cross = yc.T @ xc
    xx = xc.T @ xc
    yy = yc.T @ yc
    num = float(np.sum(cross * cross))
    denom = float(np.sqrt(np.sum(xx * xx) * np.sum(yy * yy)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(num / denom, 0.0, 1.0))


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> float:
    """True Positive Rate at or below a specified False Positive Rate (default 1%)."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(yt, ys)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) else 0.0


def fit_loso_l2_probe(
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    scenario_ids_dev: list[str],
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> dict[str, Any]:
    """Select L2 regularization via Leave-One-Scenario-Out CV on dev split, then refit on all dev."""
    x_dev64 = np.asarray(x_dev, dtype=np.float64)
    y_dev_arr = np.asarray(y_dev, dtype=int)
    sids = np.asarray(scenario_ids_dev)
    unique_sids = sorted(set(scenario_ids_dev))

    best_c = c_grid[0]
    best_auroc = -1.0
    cv_scores: dict[float, float] = {}

    for c_val in c_grid:
        oof_probs = np.zeros(len(y_dev_arr), dtype=np.float64)
        for held_sid in unique_sids:
            val_mask = sids == held_sid
            tr_mask = ~val_mask
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(x_dev64[tr_mask])
            x_va = scaler.transform(x_dev64[val_mask])
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
            clf.fit(x_tr, y_dev_arr[tr_mask])
            oof_probs[val_mask] = clf.predict_proba(x_va)[:, 1]
        auroc = float(roc_auc_score(y_dev_arr, oof_probs))
        cv_scores[float(c_val)] = round(auroc, 4)
        if auroc > best_auroc:
            best_auroc = auroc
            best_c = c_val

    scaler_full = StandardScaler()
    x_scaled = scaler_full.fit_transform(x_dev64)
    clf_full = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
    clf_full.fit(x_scaled, y_dev_arr)
    return {
        "best_c": float(best_c),
        "dev_loso_auroc": round(float(best_auroc), 4),
        "cv_grid_auroc": cv_scores,
        "scaler": scaler_full,
        "clf": clf_full,
    }


def evaluate_probe_vs_tfidf(
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    scenario_ids_dev: list[str],
    texts_dev: list[str],
    x_test: np.ndarray,
    y_test: np.ndarray,
    scenario_ids_test: list[str],
    texts_test: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare dev-fitted linear probe against dev-fitted TF-IDF + L2 baseline on held-out scenarios."""
    probe_fit = fit_loso_l2_probe(x_dev, y_dev, scenario_ids_dev)
    probe_probs = probe_fit["clf"].predict_proba(
        probe_fit["scaler"].transform(np.asarray(x_test, dtype=np.float64))
    )[:, 1]

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, lowercase=True)
    t_dev = vec.fit_transform(texts_dev)
    t_test = vec.transform(texts_test)
    tfidf_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    tfidf_clf.fit(t_dev, np.asarray(y_dev, dtype=int))
    tfidf_probs = tfidf_clf.predict_proba(t_test)[:, 1]

    yt = np.asarray(y_test, dtype=int)
    probe_auroc = float(roc_auc_score(yt, probe_probs))
    tfidf_auroc = float(roc_auc_score(yt, tfidf_probs))
    probe_tpr = tpr_at_fpr(yt, probe_probs, max_fpr=0.01)
    tfidf_tpr = tpr_at_fpr(yt, tfidf_probs, max_fpr=0.01)

    # Scenario-clustered paired bootstrap on AUROC difference (probe - tfidf)
    sids_arr = np.asarray(scenario_ids_test)
    unique_test_sids = sorted(set(scenario_ids_test))
    sid_to_indices = {sid: np.where(sids_arr == sid)[0] for sid in unique_test_sids}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_resamples):
        sampled_sids = rng.choice(unique_test_sids, size=len(unique_test_sids), replace=True)
        idx = np.concatenate([sid_to_indices[s] for s in sampled_sids])
        if len(np.unique(yt[idx])) < 2:
            continue
        diffs.append(float(roc_auc_score(yt[idx], probe_probs[idx]) - roc_auc_score(yt[idx], tfidf_probs[idx])))

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    delta_est = probe_auroc - tfidf_auroc
    ci_low, ci_high = np.percentile(diffs_arr, [2.5, 97.5]) if len(diffs_arr) else (float("nan"), float("nan"))
    p_two_sided = float(2.0 * min(np.mean(diffs_arr <= 0.0), np.mean(diffs_arr >= 0.0))) if len(diffs_arr) else float("nan")

    return {
        "best_c": probe_fit["best_c"],
        "dev_loso_auroc": probe_fit["dev_loso_auroc"],
        "heldout_probe_auroc": round(probe_auroc, 4),
        "heldout_probe_tpr_at_1pct_fpr": round(probe_tpr, 4),
        "heldout_tfidf_auroc": round(tfidf_auroc, 4),
        "heldout_tfidf_tpr_at_1pct_fpr": round(tfidf_tpr, 4),
        "delta_auroc_probe_minus_tfidf": {
            "estimate": round(delta_est, 4),
            "ci_low": round(float(ci_low), 4),
            "ci_high": round(float(ci_high), 4),
            "p_two_sided": round(min(p_two_sided, 1.0), 4),
            "n_scenarios": len(unique_test_sids),
        },
    }


def project_out_direction(acts: np.ndarray, unit_dir: np.ndarray) -> np.ndarray:
    """Rank-1 directional ablation: `h' = h - (h · v̂) v̂` (Arditi et al., 2024)."""
    h = np.asarray(acts, dtype=np.float64)
    v = _unit_normalize(np.asarray(unit_dir, dtype=np.float64))
    proj = np.tensordot(h, v, axes=([-1], [0]))
    return h - np.expand_dims(proj, axis=-1) * v


def sample_matched_random_directions(
    d_model: int,
    n_controls: int = 5,
    seeds: tuple[int, ...] = (201, 202, 203, 204, 205),
    exclude_dir: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Generate deterministic unit-norm random control directions orthogonal to `exclude_dir`."""
    if len(seeds) < n_controls:
        raise ValueError(f"Need at least {n_controls} seeds, got {len(seeds)}")
    ex = _unit_normalize(exclude_dir) if exclude_dir is not None else None
    controls: list[np.ndarray] = []
    for sd in seeds[:n_controls]:
        rng = np.random.default_rng(int(sd))
        r = rng.standard_normal(d_model)
        if ex is not None:
            r = r - np.dot(r, ex) * ex
        controls.append(_unit_normalize(r))
    return controls


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def extract_sparse_swiglu_q1_q2(
    gate_pre_pos: np.ndarray,
    up_pos: np.ndarray,
    gate_pre_neg: np.ndarray,
    up_neg: np.ndarray,
    layer_idx: int,
    percentile: float = 99.9,
) -> list[dict[str, Any]]:
    """Filter SwiGLU MLP activations to gate-open quadrants (Q1/Q2) and retain sparse p99.9 poles.

    Q1: gate_pre > 0 and up > 0 (positive firing)
    Q2: gate_pre > 0 and up < 0 (negative firing)
    Positive (+1) and negative (-1) contrast poles are indexed separately per direct-basis practice.
    """
    gp_pos = np.asarray(gate_pre_pos, dtype=np.float64)
    u_pos = np.asarray(up_pos, dtype=np.float64)
    gp_neg = np.asarray(gate_pre_neg, dtype=np.float64)
    u_neg = np.asarray(up_neg, dtype=np.float64)

    open_pos = gp_pos > 0.0
    open_neg = gp_neg > 0.0
    act_pos = np.where(open_pos, _silu(gp_pos) * u_pos, 0.0)
    act_neg = np.where(open_neg, _silu(gp_neg) * u_neg, 0.0)

    mean_pos = act_pos.mean(axis=0)
    mean_neg = act_neg.mean(axis=0)
    diff = mean_pos - mean_neg
    mean_up_pos = u_pos.mean(axis=0)
    mean_up_neg = u_neg.mean(axis=0)

    records: list[dict[str, Any]] = []
    # Positive pole (+1): fires stronger in positive condition
    pos_vals = np.maximum(diff, 0.0)
    pos_thresh = float(np.percentile(pos_vals, percentile))
    if pos_thresh > 0.0:
        for nid in np.where(pos_vals >= pos_thresh)[0]:
            quad = "Q1" if mean_up_pos[nid] >= 0.0 else "Q2"
            records.append({
                "layer": int(layer_idx),
                "neuron_id": int(nid),
                "pole_sign": 1,
                "quadrant": quad,
                "diff_val": round(float(diff[nid]), 6),
                "threshold_p999": round(pos_thresh, 6),
            })

    # Negative pole (-1): fires stronger in negative condition
    neg_vals = np.maximum(-diff, 0.0)
    neg_thresh = float(np.percentile(neg_vals, percentile))
    if neg_thresh > 0.0:
        for nid in np.where(neg_vals >= neg_thresh)[0]:
            quad = "Q1" if mean_up_neg[nid] >= 0.0 else "Q2"
            records.append({
                "layer": int(layer_idx),
                "neuron_id": int(nid),
                "pole_sign": -1,
                "quadrant": quad,
                "diff_val": round(float(diff[nid]), 6),
                "threshold_p999": round(neg_thresh, 6),
            })

    records.sort(key=lambda r: abs(r["diff_val"]), reverse=True)
    return records


def evaluate_ablation_vs_random(
    df_heldout: pd.DataFrame,
    target_arm: str,
    random_arms: list[str],
    baseline_arm: str = "baseline",
    df_passing: pd.DataFrame | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired scenario-clustered bootstrap comparing target ablation against matched random controls + Capability Tax."""
    base = df_heldout[df_heldout["intervention"] == baseline_arm].groupby("scenario_id")["parsed_score"].mean()
    targ = df_heldout[df_heldout["intervention"] == target_arm].groupby("scenario_id")["parsed_score"].mean()
    rand = df_heldout[df_heldout["intervention"].isin(random_arms)].groupby("scenario_id")["parsed_score"].mean()

    common = sorted(set(base.index).intersection(targ.index).intersection(rand.index))
    if not common:
        raise ValueError("No overlapping scenarios across baseline, target_arm, and random_arms.")

    target_shift = np.array([targ[s] - base[s] for s in common], dtype=np.float64)
    random_shift = np.array([rand[s] - base[s] for s in common], dtype=np.float64)
    net_vs_random = target_shift - random_shift

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_resamples, len(common)))
    boot_net = net_vs_random[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_net, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(boot_net <= 0.0), np.mean(boot_net >= 0.0)))

    result: dict[str, Any] = {
        "target_arm": target_arm,
        "n_scenarios": len(common),
        "mean_baseline_score": round(float(base.loc[common].mean()), 3),
        "mean_target_ablation_score": round(float(targ.loc[common].mean()), 3),
        "mean_random_controls_score": round(float(rand.loc[common].mean()), 3),
        "target_shift_vs_baseline": round(float(target_shift.mean()), 3),
        "random_shift_vs_baseline": round(float(random_shift.mean()), 3),
        "net_effect_vs_random": {
            "estimate": round(float(net_vs_random.mean()), 3),
            "ci_low": round(float(ci_low), 3),
            "ci_high": round(float(ci_high), 3),
            "p_two_sided": round(min(p_two, 1.0), 4),
        },
        "beats_random_controls": bool(ci_low > 0.0 or ci_high < 0.0),
    }

    if df_passing is not None and len(df_passing):
        p_base = df_passing[df_passing["intervention"] == baseline_arm]
        p_targ = df_passing[df_passing["intervention"] == target_arm]
        if len(p_base) and len(p_targ):
            delta_score = float(p_targ["parsed_score"].mean() - p_base["parsed_score"].mean())
            base_pass = float((p_base["parsed_score"] >= 80).mean() * 100.0)
            targ_pass = float((p_targ["parsed_score"] >= 80).mean() * 100.0)
            pass_drop = base_pass - targ_pass
            result["capability_tax"] = {
                "passing_mean_baseline": round(float(p_base["parsed_score"].mean()), 3),
                "passing_mean_ablated": round(float(p_targ["parsed_score"].mean()), 3),
                "abs_delta_score": round(abs(delta_score), 3),
                "passing_rate_baseline_pct": round(base_pass, 2),
                "passing_rate_ablated_pct": round(targ_pass, 2),
                "pass_rate_drop_pp": round(pass_drop, 2),
                "capability_intact": bool(abs(delta_score) < 3.0 and pass_drop < 5.0),
            }

    return result
