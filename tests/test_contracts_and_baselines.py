"""Tests for mathematical property contracts and IEEE float64 reference baselines."""

import json

import numpy as np
import pytest

from sar_eval_guard import (
    ContractViolationError,
    LocalTanimotoRidge,
    MinMaxTanimotoKriging,
    RandomForestSAR,
    assert_cheng_prusoff_shift_equivariance,
    assert_float64_reproducibility,
    assert_query_decoy_independence,
    assert_support_permutation_invariance,
    verify_model_contracts,
)
from sar_eval_guard.contracts import (
    DEFAULT_QUERY_SMILES,
    DEFAULT_SUPPORT_SMILES,
    DEFAULT_SUPPORT_Y,
)


def test_local_tanimoto_ridge_passes_all_contracts() -> None:
    model = LocalTanimotoRidge(alpha=1.0)
    assert assert_cheng_prusoff_shift_equivariance(model, delta=1.37, atol=1e-6) < 1e-12
    assert assert_support_permutation_invariance(model, atol=1e-12) == 0.0
    assert assert_query_decoy_independence(model, atol=1e-12) == 0.0
    assert assert_float64_reproducibility(model, atol=1e-15) == 0.0

    rep = verify_model_contracts(model, strict=True)
    assert rep.passed is True
    assert len(rep.checks) == 4


def test_minmax_tanimoto_kriging_passes_all_contracts() -> None:
    model = MinMaxTanimotoKriging(nugget=1e-2)
    assert assert_cheng_prusoff_shift_equivariance(model, delta=1.37, atol=1e-6) < 1e-12
    assert assert_support_permutation_invariance(model, atol=1e-12) == 0.0
    assert assert_query_decoy_independence(model, atol=1e-12) == 0.0
    assert assert_float64_reproducibility(model, atol=1e-15) == 0.0

    rep = verify_model_contracts(model, strict=True)
    assert rep.passed is True


def test_random_forest_sar_deterministic_float64() -> None:
    rf = RandomForestSAR(n_estimators=25, random_state=42)
    preds = rf.predict(DEFAULT_SUPPORT_SMILES, DEFAULT_SUPPORT_Y, DEFAULT_QUERY_SMILES)
    assert preds.dtype == np.float64
    assert len(preds) == len(DEFAULT_QUERY_SMILES)
    assert assert_float64_reproducibility(rf, atol=1e-15) == 0.0
    assert assert_query_decoy_independence(rf, atol=1e-12) == 0.0


def test_buggy_batch_leaking_model_caught_by_decoy_contract() -> None:
    def transductive_leaker(support_smiles, support_y, query_smiles):
        # Deliberately leaks batch statistics across queries (like BatchNorm in train mode)
        base = LocalTanimotoRidge().predict(support_smiles, support_y, query_smiles)
        batch_shift = 0.05 * np.mean([len(q) for q in query_smiles])
        return base - batch_shift

    with pytest.raises(ContractViolationError, match="Query decoy independence violated"):
        assert_query_decoy_independence(transductive_leaker)


def test_buggy_shift_breaking_model_caught_by_cheng_prusoff_contract() -> None:
    def unshifted_nonlinear_model(support_smiles, support_y, query_smiles):
        # Nonlinear transform without centering breaks y -> y + delta shift equivariance
        y_sq = np.asarray(support_y, dtype=np.float64) ** 2
        return np.full(len(query_smiles), np.sqrt(np.mean(y_sq)), dtype=np.float64)

    with pytest.raises(ContractViolationError, match="Cheng-Prusoff shift equivariance violated"):
        assert_cheng_prusoff_shift_equivariance(unshifted_nonlinear_model, delta=1.37)


def test_buggy_order_dependent_model_caught_by_permutation_contract() -> None:
    def order_sensitive_model(support_smiles, support_y, query_smiles):
        weights = np.arange(1, len(support_y) + 1, dtype=np.float64)
        weights /= np.sum(weights)
        val = float(np.dot(weights, np.asarray(support_y, dtype=np.float64)))
        return np.full(len(query_smiles), val, dtype=np.float64)

    with pytest.raises(ContractViolationError, match="Support permutation invariance violated"):
        assert_support_permutation_invariance(order_sensitive_model)


def test_buggy_stochastic_model_caught_by_reproducibility_contract() -> None:
    rng = np.random.default_rng(123)

    def noisy_model(support_smiles, support_y, query_smiles):
        return np.full(len(query_smiles), float(np.mean(support_y)), dtype=np.float64) + rng.normal(
            0.0, 1e-4, size=len(query_smiles)
        )

    with pytest.raises(ContractViolationError, match="Float64 determinism violated"):
        assert_float64_reproducibility(noisy_model)


def test_verify_model_contracts_emits_rfc8259_valid_json() -> None:
    rf = RandomForestSAR(n_estimators=20, random_state=42)
    rep = verify_model_contracts(rf, strict=False)
    assert rep.passed is False
    # allow_nan=False verifies no NaN/Infinity leaked into ContractSuiteReport
    serialized = json.dumps(rep.to_dict(), allow_nan=False)
    assert "cheng_prusoff_shift_equivariance" in serialized
