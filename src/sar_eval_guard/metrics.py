"""Scientific SAR evaluation metrics, 10k paired cluster bootstrap, and Mondrian audit."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

LN10_RT_298K: float = 1.3636  # kcal/mol per log10 affinity unit at 298.15 K

UnitType = Literal["kcal_mol", "pIC50"]


def pic50_to_kcal_mol(pic50: Sequence[float] | np.ndarray | float) -> np.ndarray | float:
    """Convert pIC50 (or pKi) values to binding free energy DeltaG in kcal/mol at 298 K."""
    if np.isscalar(pic50):
        return float(-LN10_RT_298K * float(pic50))
    arr = np.asarray(pic50, dtype=np.float64)
    return -LN10_RT_298K * arr


def kcal_mol_to_pic50(delta_g: Sequence[float] | np.ndarray | float) -> np.ndarray | float:
    """Convert DeltaG in kcal/mol at 298 K back to pIC50 units."""
    if np.isscalar(delta_g):
        return float(-float(delta_g) / LN10_RT_298K)
    arr = np.asarray(delta_g, dtype=np.float64)
    return -arr / LN10_RT_298K


def _to_kcal_pair(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    input_unit: UnitType = "kcal_mol",
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D sequences of equal length")
    if input_unit == "pIC50":
        return -LN10_RT_298K * yt, -LN10_RT_298K * yp
    if input_unit == "kcal_mol":
        return yt, yp
    raise ValueError(f"Unsupported input_unit {input_unit!r}; expected 'kcal_mol' or 'pIC50'")


def crmse_kcal(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    input_unit: UnitType = "kcal_mol",
) -> float:
    """Centered Root Mean Squared Error (cRMSE) in kcal/mol."""
    yt, yp = _to_kcal_pair(y_true, y_pred, input_unit=input_unit)
    yt_c = yt - np.mean(yt)
    yp_c = yp - np.mean(yp)
    return float(np.sqrt(np.mean((yp_c - yt_c) ** 2)))


def mae_kcal(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    input_unit: UnitType = "kcal_mol",
) -> float:
    """Mean Absolute Error (MAE) in kcal/mol."""
    yt, yp = _to_kcal_pair(y_true, y_pred, input_unit=input_unit)
    return float(np.mean(np.abs(yp - yt)))


def pearson_r(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Pearson linear correlation coefficient."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) != len(yp) or len(yt) < 2:
        return 0.0
    if np.std(yt) == 0.0 or np.std(yp) == 0.0:
        return 0.0
    return float(pearsonr(yt, yp).statistic)


def spearman_rho(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Spearman rank correlation coefficient."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) != len(yp) or len(yt) < 2:
        return 0.0
    if np.std(yt) == 0.0 or np.std(yp) == 0.0:
        return 0.0
    return float(spearmanr(yt, yp).statistic)


def target_weighted_r(
    y_true: Sequence[float] | Mapping[str, Sequence[float]],
    y_pred: Sequence[float] | Mapping[str, Sequence[float]],
    target_ids: Sequence[str] | None = None,
) -> float:
    """Sample-weighted average Pearson r across evaluation targets (r_wt)."""
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    if isinstance(y_true, Mapping) and isinstance(y_pred, Mapping):
        if set(y_true.keys()) != set(y_pred.keys()):
            raise ValueError("y_true and y_pred target mappings must share identical keys")
        for key in sorted(y_true.keys()):
            groups.append(
                (
                    np.asarray(y_true[key], dtype=np.float64),
                    np.asarray(y_pred[key], dtype=np.float64),
                )
            )
    else:
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        if len(yt) != len(yp):
            raise ValueError("y_true and y_pred must have equal length")
        if target_ids is None:
            return pearson_r(yt, yp)
        if len(target_ids) != len(yt):
            raise ValueError("target_ids must match length of y_true")
        grouped_idx: dict[str, list[int]] = defaultdict(list)
        for idx, tid in enumerate(target_ids):
            grouped_idx[str(tid)].append(idx)
        for tid in sorted(grouped_idx.keys()):
            idxs = grouped_idx[tid]
            groups.append((yt[idxs], yp[idxs]))

    total_n = 0
    weighted_sum = 0.0
    for yt_g, yp_g in groups:
        if len(yt_g) < 2:
            continue
        r_g = pearson_r(yt_g, yp_g)
        weighted_sum += len(yt_g) * r_g
        total_n += len(yt_g)
    return float(weighted_sum / total_n) if total_n > 0 else 0.0


def top_k_hit_rate(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    k: int = 3,
    *,
    higher_is_better: bool = True,
    active_threshold: float | None = None,
) -> float:
    """Fraction of true top actives (or >= threshold) captured in predicted top-k."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D sequences of equal length")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    k_eff = min(k, len(yt))
    pred_order = np.argsort(-yp if higher_is_better else yp, kind="mergesort")
    pred_top_k = set(pred_order[:k_eff].tolist())

    if active_threshold is not None:
        if higher_is_better:
            true_actives = set(np.flatnonzero(yt >= active_threshold).tolist())
        else:
            true_actives = set(np.flatnonzero(yt <= active_threshold).tolist())
        if not true_actives:
            return 0.0
        denom = min(k_eff, len(true_actives))
        return float(len(pred_top_k.intersection(true_actives)) / denom)

    true_order = np.argsort(-yt if higher_is_better else yt, kind="mergesort")
    true_top_k = set(true_order[:k_eff].tolist())
    return float(len(pred_top_k.intersection(true_top_k)) / k_eff)


def top_1_regret(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    higher_is_better: bool = True,
) -> float:
    """Simple potency regret between oracle best compound and top-1 predicted pick."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D sequences of equal length")

    if higher_is_better:
        pick_idx = int(np.argmax(yp))
        return float(np.max(yt) - yt[pick_idx])
    pick_idx = int(np.argmin(yp))
    return float(yt[pick_idx] - np.min(yt))


def winner_to_front_at_budget(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    budget: int = 3,
    *,
    higher_is_better: bool = True,
    target_ids: Sequence[str] | None = None,
    tie_atol: float = 1e-12,
) -> float:
    """DMTA Winner-to-Front at synthesis budget B (W2F@B).

    Returns 1.0 if at least one true optimal compound appears within the top-B
    predicted candidates (or the mean W2F@B across targets when ``target_ids`` is given).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D sequences of equal length")
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")

    def _single_w2f(t_arr: np.ndarray, p_arr: np.ndarray) -> float:
        b_eff = min(budget, len(t_arr))
        pred_order = np.argsort(-p_arr if higher_is_better else p_arr, kind="mergesort")
        front = set(pred_order[:b_eff].tolist())
        best_val = np.max(t_arr) if higher_is_better else np.min(t_arr)
        winners = set(np.flatnonzero(np.abs(t_arr - best_val) <= tie_atol).tolist())
        return 1.0 if len(front.intersection(winners)) > 0 else 0.0

    if target_ids is None:
        return _single_w2f(yt, yp)

    if len(target_ids) != len(yt):
        raise ValueError("target_ids must match length of y_true")
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, tid in enumerate(target_ids):
        grouped[str(tid)].append(idx)
    scores = [_single_w2f(yt[idxs], yp[idxs]) for idxs in grouped.values()]
    return float(np.mean(scores)) if scores else 0.0


@dataclass(frozen=True)
class BootstrapComparison:
    """Paired cluster bootstrap result comparing Model A vs Model B."""

    n_samples: int
    n_clusters: int
    n_resamples: int
    alpha: float
    metric_a: float
    ci_a: tuple[float, float]
    metric_b: float
    ci_b: tuple[float, float]
    delta_a_minus_b: float
    delta_ci: tuple[float, float]
    p_value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_cluster_bootstrap(
    y_true: Sequence[float],
    y_pred_a: Sequence[float],
    y_pred_b: Sequence[float],
    cluster_ids: Sequence[str] | None = None,
    *,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapComparison:
    """Run paired cluster bootstrap (default 10,000 resamples) with 95% CIs and p-value."""
    yt = np.asarray(y_true, dtype=np.float64)
    ya = np.asarray(y_pred_a, dtype=np.float64)
    yb = np.asarray(y_pred_b, dtype=np.float64)
    if not (len(yt) == len(ya) == len(yb)) or len(yt) == 0:
        raise ValueError("y_true, y_pred_a, and y_pred_b must be non-empty of equal length")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    fn = crmse_kcal if metric_fn is None else metric_fn

    if cluster_ids is None:
        clusters = [np.array([i], dtype=np.int64) for i in range(len(yt))]
    else:
        if len(cluster_ids) != len(yt):
            raise ValueError("cluster_ids must match length of y_true")
        grouped: dict[str, list[int]] = defaultdict(list)
        for i, cid in enumerate(cluster_ids):
            grouped[str(cid)].append(i)
        clusters = [np.asarray(grouped[k], dtype=np.int64) for k in sorted(grouped.keys())]

    n_clusters = len(clusters)
    if n_clusters < 2:
        raise ValueError("Paired cluster bootstrap requires at least 2 distinct clusters")
    rng = np.random.default_rng(seed)

    point_a = float(fn(yt, ya))
    point_b = float(fn(yt, yb))
    point_delta = point_a - point_b

    boot_a = np.empty(n_resamples, dtype=np.float64)
    boot_b = np.empty(n_resamples, dtype=np.float64)

    for b_idx in range(n_resamples):
        sampled_cluster_ids = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([clusters[c] for c in sampled_cluster_ids])
        boot_a[b_idx] = float(fn(yt[idx], ya[idx]))
        boot_b[b_idx] = float(fn(yt[idx], yb[idx]))

    deltas = boot_a - boot_b
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    ci_a = (float(np.percentile(boot_a, lo_q)), float(np.percentile(boot_a, hi_q)))
    ci_b = (float(np.percentile(boot_b, lo_q)), float(np.percentile(boot_b, hi_q)))
    delta_ci = (float(np.percentile(deltas, lo_q)), float(np.percentile(deltas, hi_q)))

    p_pos = float((np.sum(deltas >= 0.0) + 1.0) / (n_resamples + 1.0))
    p_neg = float((np.sum(deltas <= 0.0) + 1.0) / (n_resamples + 1.0))
    p_value = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return BootstrapComparison(
        n_samples=len(yt),
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        alpha=alpha,
        metric_a=point_a,
        ci_a=ci_a,
        metric_b=point_b,
        ci_b=ci_b,
        delta_a_minus_b=point_delta,
        delta_ci=delta_ci,
        p_value=p_value,
    )


@dataclass(frozen=True)
class MondrianAuditReport:
    """Empirical coverage and quantile-crossing audit for Mondrian conformal intervals."""

    n_samples: int
    coverage_by_level: dict[str, float]
    per_stratum_coverage: dict[str, dict[str, float]]
    coverage_tolerance: float
    min_stratum_coverage: dict[str, float]
    undercovered_strata: dict[str, list[str]]
    intra_level_crossings: int
    nested_level_crossings: int
    total_crossings: int
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mondrian_coverage_audit(
    y_true: Sequence[float],
    intervals: Mapping[float, tuple[Sequence[float], Sequence[float]]],
    *,
    strata: Sequence[str] | None = None,
    coverage_tolerance: float = 0.05,
) -> MondrianAuditReport:
    """Audit empirical 80%/90% conformal coverage and verify 0 quantile crossings.

    Parameters
    ----------
    y_true:
        Observed target values of length N.
    intervals:
        Mapping ``{nominal_coverage: (q_lo, q_hi)}``, e.g.
        ``{0.80: (lo80, hi80), 0.90: (lo90, hi90)}``.
    strata:
        Optional group labels of length N. Every group must meet the coverage floor.
    coverage_tolerance:
        Maximum allowed under-coverage below nominal (``empirical >= nominal - tol``).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    if yt.ndim != 1 or not np.isfinite(yt).all():
        raise ValueError("y_true must be a finite 1D sequence")
    n = yt.size
    if not n or not intervals:
        raise ValueError("y_true and intervals must be non-empty")
    if not np.isfinite(coverage_tolerance) or not 0.0 <= coverage_tolerance <= 1.0:
        raise ValueError("coverage_tolerance must be finite and in [0, 1]")
    if strata is not None and len(strata) != n:
        raise ValueError("strata must match length of y_true")

    grouped: dict[str, list[int]] = defaultdict(list)
    if strata is not None:
        for idx, label in enumerate(strata):
            grouped[str(label)].append(idx)

    sorted_levels = sorted(float(lvl) for lvl in intervals.keys())
    parsed: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    intra_crossings = 0
    coverage_by_level: dict[str, float] = {}
    per_stratum_coverage: dict[str, dict[str, float]] = {}
    min_stratum_coverage: dict[str, float] = {}
    undercovered_strata: dict[str, list[str]] = {}

    all_ok = True
    for lvl in sorted_levels:
        if not np.isfinite(lvl) or not 0.0 < lvl <= 1.0:
            raise ValueError("Nominal coverage levels must be finite and in (0, 1]")
        lo_raw, hi_raw = intervals[lvl]
        lo = np.asarray(lo_raw, dtype=np.float64)
        hi = np.asarray(hi_raw, dtype=np.float64)
        if lo.shape != yt.shape or hi.shape != yt.shape:
            raise ValueError(f"Interval arrays for level {lvl} must match the shape of y_true")
        if not np.isfinite(lo).all() or not np.isfinite(hi).all():
            raise ValueError(f"Interval bounds for level {lvl} must be finite")
        parsed[lvl] = (lo, hi)

        intra_crossings += int(np.sum(lo > hi))
        covered = (yt >= lo) & (yt <= hi)
        emp_cov = float(np.mean(covered))
        lvl_key = f"{lvl:.2f}"
        if float(lvl_key) != lvl:
            lvl_key = str(lvl)
        coverage_by_level[lvl_key] = round(emp_cov, 6)
        # Avoid rejecting exact boundary values such as 0.70 against 0.80 minus 0.10.
        floor = round(lvl - coverage_tolerance, 15)
        if emp_cov < floor:
            all_ok = False

        if grouped:
            rates = {name: float(np.mean(covered[idxs])) for name, idxs in sorted(grouped.items())}
            per_stratum_coverage[lvl_key] = {name: round(rate, 6) for name, rate in rates.items()}
            min_stratum_coverage[lvl_key] = round(min(rates.values()), 6)
            undercovered_strata[lvl_key] = [name for name, rate in rates.items() if rate < floor]
            if undercovered_strata[lvl_key]:
                all_ok = False

    nested_crossings = 0
    for i in range(len(sorted_levels) - 1):
        narrow_lvl = sorted_levels[i]
        wide_lvl = sorted_levels[i + 1]
        lo_narrow, hi_narrow = parsed[narrow_lvl]
        lo_wide, hi_wide = parsed[wide_lvl]
        nested_crossings += int(np.sum((lo_wide > lo_narrow) | (hi_wide < hi_narrow)))

    total_crossings = intra_crossings + nested_crossings
    if total_crossings > 0:
        all_ok = False

    return MondrianAuditReport(
        n_samples=n,
        coverage_by_level=coverage_by_level,
        per_stratum_coverage=per_stratum_coverage,
        coverage_tolerance=coverage_tolerance,
        min_stratum_coverage=min_stratum_coverage,
        undercovered_strata=undercovered_strata,
        intra_level_crossings=intra_crossings,
        nested_level_crossings=nested_crossings,
        total_crossings=total_crossings,
        passed=all_ok,
    )
