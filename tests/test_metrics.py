"""Tests for kcal/mol cRMSE, DMTA W2F@B regret, 10k cluster bootstrap, and Mondrian audit."""

import numpy as np
import pytest

from sar_eval_guard import (
    LN10_RT_298K,
    crmse_kcal,
    kcal_mol_to_pic50,
    mae_kcal,
    mondrian_coverage_audit,
    paired_cluster_bootstrap,
    pearson_r,
    pic50_to_kcal_mol,
    spearman_rho,
    target_weighted_r,
    top_1_regret,
    top_k_hit_rate,
    winner_to_front_at_budget,
)


def test_pic50_kcal_conversion_roundtrip() -> None:
    assert LN10_RT_298K == pytest.approx(1.3636, abs=1e-9)
    pic50 = np.array([5.0, 7.0, 9.0])
    dg = pic50_to_kcal_mol(pic50)
    assert dg == pytest.approx(-LN10_RT_298K * pic50)
    assert kcal_mol_to_pic50(dg) == pytest.approx(pic50)
    assert pic50_to_kcal_mol(1.0) == pytest.approx(-1.3636)


def test_crmse_and_mae_kcal_with_offset_invariance() -> None:
    yt = np.array([6.0, 7.0, 8.0, 9.0])
    yp = yt + 1.5  # constant assay offset
    assert crmse_kcal(yt, yp, input_unit="pIC50") == pytest.approx(0.0, abs=1e-12)
    assert mae_kcal(yt, yp, input_unit="pIC50") == pytest.approx(1.5 * LN10_RT_298K, abs=1e-9)


def test_correlations_and_target_weighted_r() -> None:
    yt = [1.0, 2.0, 3.0, 4.0]
    yp = [1.1, 1.9, 3.2, 3.9]
    assert pearson_r(yt, yp) > 0.99
    assert spearman_rho(yt, yp) == pytest.approx(1.0)

    r_wt_map = target_weighted_r(
        {"t1": [1.0, 2.0, 3.0, 4.0], "t2": [1.0, 2.0]},
        {"t1": [1.0, 2.0, 3.0, 4.0], "t2": [2.0, 1.0]},
    )
    # t1 has n=4 (r=1.0), t2 has n=2 (r=-1.0) -> (4*1 + 2*(-1)) / 6 = 1/3
    assert r_wt_map == pytest.approx(1.0 / 3.0, abs=1e-9)

    r_wt_flat = target_weighted_r(
        [1.0, 2.0, 3.0, 4.0, 1.0, 2.0],
        [1.0, 2.0, 3.0, 4.0, 2.0, 1.0],
        target_ids=["t1", "t1", "t1", "t1", "t2", "t2"],
    )
    assert r_wt_flat == pytest.approx(1.0 / 3.0, abs=1e-9)


def test_dmta_regret_hit_rate_and_w2f_at_budget() -> None:
    # pIC50: higher is better; best is index 3 (9.5), predicted top-1 is index 2 (true 8.4)
    yt = [6.0, 7.2, 8.4, 9.5, 5.1]
    yp = [5.8, 7.0, 9.1, 8.8, 5.0]
    assert top_1_regret(yt, yp, higher_is_better=True) == pytest.approx(9.5 - 8.4)
    assert winner_to_front_at_budget(yt, yp, budget=1, higher_is_better=True) == 0.0
    assert winner_to_front_at_budget(yt, yp, budget=2, higher_is_better=True) == 1.0
    assert top_k_hit_rate(yt, yp, k=2, higher_is_better=True) == pytest.approx(1.0)

    # Multi-target W2F@3
    w2f_multi = winner_to_front_at_budget(
        [1.0, 3.0, 2.0, 10.0, 1.0, 2.0],
        [1.0, 3.0, 2.0, 0.0, 1.0, 2.0],
        budget=1,
        target_ids=["A", "A", "A", "B", "B", "B"],
    )
    assert w2f_multi == pytest.approx(0.5)


def test_kcal_lower_is_better_regret_and_w2f() -> None:
    # DeltaG kcal/mol: more negative is stronger binding
    yt = [-7.0, -8.5, -10.2, -9.0]
    yp = [-7.1, -8.4, -9.8, -9.9]  # predicted best is index 3 (true -9.0 vs oracle -10.2)
    assert top_1_regret(yt, yp, higher_is_better=False) == pytest.approx(1.2)
    assert winner_to_front_at_budget(yt, yp, budget=2, higher_is_better=False) == 1.0


def test_paired_cluster_bootstrap_10k_significant_difference() -> None:
    rng = np.random.default_rng(7)
    n_clusters = 25
    yt_parts, ya_parts, yb_parts, cids = [], [], [], []
    for c in range(n_clusters):
        true_c = rng.normal(-8.5, 1.0, size=6)
        pred_a = true_c + rng.normal(0.0, 0.15, size=6)
        pred_b = true_c + rng.normal(0.0, 0.90, size=6)
        yt_parts.append(true_c)
        ya_parts.append(pred_a)
        yb_parts.append(pred_b)
        cids.extend([f"target_{c}"] * 6)

    comp = paired_cluster_bootstrap(
        np.concatenate(yt_parts),
        np.concatenate(ya_parts),
        np.concatenate(yb_parts),
        cluster_ids=cids,
        n_resamples=10000,
        seed=42,
    )
    assert comp.n_resamples == 10000
    assert comp.n_clusters == 25
    assert comp.metric_a < comp.metric_b
    assert comp.delta_a_minus_b < 0.0
    assert comp.ci_a[0] <= comp.metric_a <= comp.ci_a[1]
    assert comp.delta_ci[1] < 0.0
    assert comp.p_value < 0.005


def test_paired_cluster_bootstrap_rejects_one_cluster() -> None:
    with pytest.raises(ValueError, match="at least 2 distinct clusters"):
        paired_cluster_bootstrap([1, 2], [1, 2], [2, 1], cluster_ids=["A", "A"])
    with pytest.raises(ValueError, match="at least 2 distinct clusters"):
        paired_cluster_bootstrap([1], [1], [2])


@pytest.mark.parametrize("field", ["truth", "lower", "upper", "level", "tolerance"])
def test_mondrian_rejects_nonfinite_inputs(field: str) -> None:
    values = {"truth": 0.0, "lower": -1.0, "upper": 1.0, "level": 0.9, "tolerance": 0.05}
    for invalid in (np.nan, np.inf, -np.inf):
        values[field] = invalid
        with pytest.raises(ValueError, match="finite"):
            mondrian_coverage_audit(
                [values["truth"]],
                {values["level"]: ([values["lower"]], [values["upper"]])},
                coverage_tolerance=values["tolerance"],
            )


def test_mondrian_fails_when_pooled_coverage_hides_a_missed_stratum() -> None:
    report = mondrian_coverage_audit(
        [0.0] * 9 + [2.0],
        {0.9: ([-1.0] * 10, [1.0] * 10)},
        strata=["major"] * 9 + ["minor"],
    )
    assert report.coverage_by_level == {"0.90": 0.9}
    assert report.total_crossings == 0
    assert report.min_stratum_coverage == {"0.90": 0.0}
    assert report.undercovered_strata == {"0.90": ["minor"]}
    assert not report.passed


def test_mondrian_accepts_exact_floor_and_keeps_distinct_nominal_levels() -> None:
    bounds = ([-1.0] * 10, [1.0] * 10)
    report = mondrian_coverage_audit(
        [0.0] * 7 + [2.0] * 3,
        {0.799: bounds, 0.80: bounds},
        strata=["group"] * 10,
        coverage_tolerance=0.10,
    )
    assert report.passed
    assert report.undercovered_strata == {"0.799": [], "0.80": []}


def test_mondrian_coverage_audit_passes_and_catches_crossings() -> None:
    rng = np.random.default_rng(99)
    yt = rng.normal(0.0, 1.0, size=200)
    # Standard normal 80% (~1.2816) and 90% (~1.6449) intervals
    lo80, hi80 = np.full(200, -1.35), np.full(200, 1.35)
    lo90, hi90 = np.full(200, -1.75), np.full(200, 1.75)
    strata = ["scaffold_A" if i < 100 else "scaffold_B" for i in range(200)]

    ok = mondrian_coverage_audit(
        yt, {0.80: (lo80, hi80), 0.90: (lo90, hi90)}, strata=strata
    )
    assert ok.total_crossings == 0
    assert ok.passed is True
    assert "0.80" in ok.per_stratum_coverage

    # Inject nested crossing (90% narrower than 80% at index 0) and intra-level crossing at index 1
    lo90_bad = lo90.copy()
    lo90_bad[0] = -1.0  # > lo80[0] = -1.35 -> nested crossing
    lo80_bad = lo80.copy()
    lo80_bad[1] = 2.0   # > hi80[1] = 1.35 -> intra crossing
    bad = mondrian_coverage_audit(yt, {0.80: (lo80_bad, hi80), 0.90: (lo90_bad, hi90)})
    assert bad.intra_level_crossings == 1
    assert bad.nested_level_crossings == 1
    assert bad.total_crossings == 2
    assert bad.passed is False
