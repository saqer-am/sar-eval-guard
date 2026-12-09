"""Black-box mathematical invariant contracts for few-shot SAR prediction models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np

PredictFn = Callable[[Sequence[str], Sequence[float], Sequence[str]], Sequence[float]]

DEFAULT_SUPPORT_SMILES: tuple[str, ...] = (
    "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1Nc1nc(-c2cccnc2)nc2nn(C)cc12",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "CC(C)(C)c1ccc(C(=O)Nc2ccc(Oc3ccnc4ccccc34)cc2)cc1",
    "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CN1CCN(c2ccc3nc(-c4ccc(N)cc4)[nH]c3c2)CC1",
)

DEFAULT_SUPPORT_Y: tuple[float, ...] = (7.85, 8.12, 6.94, 5.42, 4.88, 7.31)

DEFAULT_QUERY_SMILES: tuple[str, ...] = (
    "COc1ccc2nc(N)sc2c1",
    "Cc1nc2ccccc2n1CC(=O)N1CCCC1",
    "O=C(Nc1ccc(Cl)cc1)c1ccncc1",
    "FC(F)(F)c1ccc(N2CCNCC2)nc1",
)

DEFAULT_DECOY_SMILES: tuple[str, ...] = (
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(=O)Oc1ccccc1C(=O)O",
    "c1ccc2c(c1)ccc1ccccc12",
    "O=C(O)c1cccnc1",
)


class ContractViolationError(AssertionError):
    """Raised when a model violates a required mathematical SAR invariant."""

    def __init__(self, message: str, max_abs_diff: float | None = None) -> None:
        super().__init__(message)
        self.max_abs_diff = max_abs_diff


@dataclass(frozen=True)
class ContractCheckResult:
    """Result for a single black-box mathematical property contract."""

    name: str
    passed: bool
    max_abs_diff: float | None
    tolerance: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContractSuiteReport:
    """Aggregated result across all mathematical property contracts."""

    passed: bool
    checks: list[ContractCheckResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
        }


def _invoke_predict(
    predict_fn: PredictFn,
    support_smiles: Sequence[str],
    support_y: Sequence[float],
    query_smiles: Sequence[str],
) -> np.ndarray:
    preds = np.asarray(
        predict_fn(list(support_smiles), np.asarray(support_y, dtype=np.float64), list(query_smiles)),
        dtype=np.float64,
    )
    if preds.ndim != 1 or len(preds) != len(query_smiles):
        raise ContractViolationError(
            f"predict_fn returned shape {preds.shape}, expected ({len(query_smiles)},)"
        )
    if not np.all(np.isfinite(preds)):
        raise ContractViolationError("predict_fn returned non-finite (NaN or Inf) predictions")
    return preds


def assert_cheng_prusoff_shift_equivariance(
    predict_fn: PredictFn,
    support_smiles: Sequence[str] = DEFAULT_SUPPORT_SMILES,
    support_y: Sequence[float] = DEFAULT_SUPPORT_Y,
    query_smiles: Sequence[str] = DEFAULT_QUERY_SMILES,
    *,
    delta: float = 1.37,
    atol: float = 1e-6,
) -> float:
    """Assert f(S, y + delta, Q) == f(S, y, Q) + delta within atol.

    Models assay-offset / Cheng-Prusoff pIC50 <-> pKi shift equivariance: shifting
    every support label by a constant ``delta`` must shift every query prediction
    by the exact same ``delta``.
    """
    base = _invoke_predict(predict_fn, support_smiles, support_y, query_smiles)
    shifted_y = np.asarray(support_y, dtype=np.float64) + float(delta)
    shifted = _invoke_predict(predict_fn, support_smiles, shifted_y, query_smiles)

    max_diff = float(np.max(np.abs((shifted - base) - float(delta))))
    if max_diff > atol:
        raise ContractViolationError(
            f"Cheng-Prusoff shift equivariance violated (delta={delta}): "
            f"max_abs_diff={max_diff:.3e} > atol={atol:.3e}",
            max_abs_diff=max_diff,
        )
    return max_diff


def assert_support_permutation_invariance(
    predict_fn: PredictFn,
    support_smiles: Sequence[str] = DEFAULT_SUPPORT_SMILES,
    support_y: Sequence[float] = DEFAULT_SUPPORT_Y,
    query_smiles: Sequence[str] = DEFAULT_QUERY_SMILES,
    *,
    atol: float = 1e-12,
    seed: int = 42,
    n_permutations: int = 3,
) -> float:
    """Assert predictions are invariant to arbitrary permutations of the support set."""
    if len(support_smiles) != len(support_y):
        raise ValueError("support_smiles and support_y must have equal length")

    base = _invoke_predict(predict_fn, support_smiles, support_y, query_smiles)
    rng = np.random.default_rng(seed)
    worst_diff = 0.0

    for _ in range(max(1, n_permutations)):
        perm = rng.permutation(len(support_smiles))
        perm_smiles = [support_smiles[i] for i in perm]
        perm_y = [float(support_y[i]) for i in perm]
        perm_pred = _invoke_predict(predict_fn, perm_smiles, perm_y, query_smiles)
        diff = float(np.max(np.abs(perm_pred - base)))
        worst_diff = max(worst_diff, diff)

    if worst_diff > atol:
        raise ContractViolationError(
            f"Support permutation invariance violated: "
            f"max_abs_diff={worst_diff:.3e} > atol={atol:.3e}",
            max_abs_diff=worst_diff,
        )
    return worst_diff


def assert_query_decoy_independence(
    predict_fn: PredictFn,
    support_smiles: Sequence[str] = DEFAULT_SUPPORT_SMILES,
    support_y: Sequence[float] = DEFAULT_SUPPORT_Y,
    query_smiles: Sequence[str] = DEFAULT_QUERY_SMILES,
    decoy_smiles: Sequence[str] | None = None,
    *,
    atol: float = 1e-12,
) -> float:
    """Assert predictions for a query do not depend on co-batched query decoys.

    Checks both:
    1. Adding decoy molecules to the query batch leaves original query predictions unchanged.
    2. Evaluating each query singly matches batched evaluation (blocks batch-norm/transductive leakage).
    """
    decoys = list(DEFAULT_DECOY_SMILES if decoy_smiles is None else decoy_smiles)
    base = _invoke_predict(predict_fn, support_smiles, support_y, query_smiles)

    batched_with_decoys = _invoke_predict(
        predict_fn, support_smiles, support_y, list(query_smiles) + decoys
    )
    decoy_diff = float(np.max(np.abs(batched_with_decoys[: len(query_smiles)] - base)))

    singleton_preds = np.array(
        [
            _invoke_predict(predict_fn, support_smiles, support_y, [q])[0]
            for q in query_smiles
        ],
        dtype=np.float64,
    )
    singleton_diff = float(np.max(np.abs(singleton_preds - base)))
    worst_diff = max(decoy_diff, singleton_diff)

    if worst_diff > atol:
        raise ContractViolationError(
            f"Query decoy independence violated (decoy_diff={decoy_diff:.3e}, "
            f"singleton_diff={singleton_diff:.3e}) > atol={atol:.3e}",
            max_abs_diff=worst_diff,
        )
    return worst_diff


def assert_float64_reproducibility(
    predict_fn: PredictFn,
    support_smiles: Sequence[str] = DEFAULT_SUPPORT_SMILES,
    support_y: Sequence[float] = DEFAULT_SUPPORT_Y,
    query_smiles: Sequence[str] = DEFAULT_QUERY_SMILES,
    *,
    atol: float = 1e-15,
    n_repeats: int = 3,
) -> float:
    """Assert repeated deterministic calls agree to IEEE float64 precision."""
    first = _invoke_predict(predict_fn, support_smiles, support_y, query_smiles)
    worst_diff = 0.0
    for _ in range(max(1, n_repeats - 1)):
        nxt = _invoke_predict(predict_fn, support_smiles, support_y, query_smiles)
        diff = float(np.max(np.abs(nxt - first)))
        worst_diff = max(worst_diff, diff)

    if worst_diff > atol:
        raise ContractViolationError(
            f"Float64 determinism violated: max_abs_diff={worst_diff:.3e} > atol={atol:.3e}",
            max_abs_diff=worst_diff,
        )
    return worst_diff


def verify_model_contracts(
    predict_fn: PredictFn,
    support_smiles: Sequence[str] = DEFAULT_SUPPORT_SMILES,
    support_y: Sequence[float] = DEFAULT_SUPPORT_Y,
    query_smiles: Sequence[str] = DEFAULT_QUERY_SMILES,
    decoy_smiles: Sequence[str] | None = None,
    *,
    delta: float = 1.37,
    strict: bool = False,
) -> ContractSuiteReport:
    """Run all 4 black-box SAR contracts and return a structured ContractSuiteReport."""
    checks: list[ContractCheckResult] = []
    specs: list[tuple[str, float, Callable[[], float]]] = [
        (
            "cheng_prusoff_shift_equivariance",
            1e-6,
            lambda: assert_cheng_prusoff_shift_equivariance(
                predict_fn, support_smiles, support_y, query_smiles, delta=delta, atol=1e-6
            ),
        ),
        (
            "support_permutation_invariance",
            1e-12,
            lambda: assert_support_permutation_invariance(
                predict_fn, support_smiles, support_y, query_smiles, atol=1e-12
            ),
        ),
        (
            "query_decoy_independence",
            1e-12,
            lambda: assert_query_decoy_independence(
                predict_fn, support_smiles, support_y, query_smiles, decoy_smiles=decoy_smiles, atol=1e-12
            ),
        ),
        (
            "float64_reproducibility",
            1e-15,
            lambda: assert_float64_reproducibility(
                predict_fn, support_smiles, support_y, query_smiles, atol=1e-15
            ),
        ),
    ]

    all_passed = True
    for name, tol, fn in specs:
        try:
            diff = fn()
            checks.append(
                ContractCheckResult(
                    name=name,
                    passed=True,
                    max_abs_diff=diff,
                    tolerance=tol,
                    detail="ok",
                )
            )
        except ContractViolationError as exc:
            all_passed = False
            checks.append(
                ContractCheckResult(
                    name=name,
                    passed=False,
                    max_abs_diff=exc.max_abs_diff,
                    tolerance=tol,
                    detail=str(exc),
                )
            )
            if strict:
                raise

    return ContractSuiteReport(passed=all_passed, checks=checks)
