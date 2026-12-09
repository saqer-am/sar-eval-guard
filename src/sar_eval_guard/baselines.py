"""IEEE float64 reference baselines for leakage-free few-shot SAR evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

from .firewall import _parse_molecule


def _morgan_bit_matrix(
    smiles_list: Sequence[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Compute dense IEEE float64 Morgan fingerprint bit matrix of shape (N, n_bits)."""
    mat = np.zeros((len(smiles_list), n_bits), dtype=np.float64)
    gen = (
        rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        if hasattr(rdFingerprintGenerator, "GetMorganGenerator")
        else None
    )
    for idx, smi in enumerate(smiles_list):
        mol = _parse_molecule(smi, desalt=True)
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {idx}: {smi!r}")
        fp = (
            gen.GetFingerprint(mol)
            if gen is not None
            else AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        )
        arr = np.zeros((n_bits,), dtype=np.float64)
        DataStructs.ConvertToNumpyArray(fp, arr)
        mat[idx] = arr
    return mat


def _morgan_count_matrix(
    smiles_list: Sequence[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Compute dense IEEE float64 Morgan count fingerprint matrix of shape (N, n_bits)."""
    mat = np.zeros((len(smiles_list), n_bits), dtype=np.float64)
    gen = (
        rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        if hasattr(rdFingerprintGenerator, "GetMorganGenerator")
        else None
    )
    for idx, smi in enumerate(smiles_list):
        mol = _parse_molecule(smi, desalt=True)
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {idx}: {smi!r}")
        if gen is not None:
            cfp = gen.GetCountFingerprint(mol)
            nz = cfp.GetNonzeroElements()
        else:
            cfp = AllChem.GetHashedMorganFingerprint(mol, radius, nBits=n_bits)
            nz = cfp.GetNonzeroElements()
        for bit_idx, count in nz.items():
            mat[idx, bit_idx % n_bits] += float(count)
    return mat


def _canonical_support_order(
    support_smiles: Sequence[str],
    support_y: Sequence[float],
) -> tuple[list[str], np.ndarray]:
    """Sort support pairs deterministically by (canonical_smiles, y) for strict permutation invariance."""
    if len(support_smiles) != len(support_y):
        raise ValueError("support_smiles and support_y must have equal length")
    if len(support_smiles) == 0:
        raise ValueError("support set must be non-empty")

    keyed: list[tuple[str, float, str]] = []
    for smi, y_val in zip(support_smiles, support_y):
        mol = _parse_molecule(smi, desalt=True)
        if mol is None:
            raise ValueError(f"Invalid support SMILES: {smi!r}")
        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        keyed.append((canon, float(y_val), smi))

    keyed.sort(key=lambda item: (item[0], item[1]))
    ordered_smiles = [item[2] for item in keyed]
    ordered_y = np.asarray([item[1] for item in keyed], dtype=np.float64)
    return ordered_smiles, ordered_y


def _tanimoto_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact binary Tanimoto (Jaccard) kernel matrix K_{ij} = (a_i . b_j) / (||a_i|| + ||b_j|| - a_i . b_j)."""
    dot = a @ b.T
    norm_a = np.sum(a, axis=1, keepdims=True)
    norm_b = np.sum(b, axis=1, keepdims=True).T
    denom = norm_a + norm_b - dot
    out = np.zeros_like(dot, dtype=np.float64)
    mask = denom > 0.0
    out[mask] = dot[mask] / denom[mask]
    return out


def _minmax_tanimoto_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact MinMax (Ruzicka) kernel on non-negative count matrices in float64."""
    n_a = a.shape[0]
    n_b = b.shape[0]
    out = np.zeros((n_a, n_b), dtype=np.float64)
    for i in range(n_a):
        ai = a[i : i + 1]
        num = np.sum(np.minimum(ai, b), axis=1)
        den = np.sum(np.maximum(ai, b), axis=1)
        mask = den > 0.0
        row = np.zeros(n_b, dtype=np.float64)
        row[mask] = num[mask] / den[mask]
        out[i] = row
    return out


class LocalTanimotoRidge:
    """Centered Tanimoto-kernel Ridge baseline in strict IEEE float64.

    Guaranteed to satisfy Cheng-Prusoff shift equivariance, support permutation
    invariance, query decoy independence, and deterministic float64 reproducibility.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        radius: int = 2,
        n_bits: int = 2048,
    ) -> None:
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)
        self.radius = int(radius)
        self.n_bits = int(n_bits)

    def predict(
        self,
        support_smiles: Sequence[str],
        support_y: Sequence[float],
        query_smiles: Sequence[str],
    ) -> np.ndarray:
        """Predict query activities given a support set."""
        if len(query_smiles) == 0:
            return np.empty((0,), dtype=np.float64)
        ordered_smiles, y_s = _canonical_support_order(support_smiles, support_y)
        x_s = _morgan_bit_matrix(ordered_smiles, radius=self.radius, n_bits=self.n_bits)
        x_q = _morgan_bit_matrix(query_smiles, radius=self.radius, n_bits=self.n_bits)

        mu = float(np.mean(y_s))
        y_centered = y_s - mu

        k_ss = _tanimoto_kernel(x_s, x_s)
        k_ss[np.diag_indices_from(k_ss)] += self.alpha
        dual_weights = np.linalg.solve(k_ss, y_centered)

        k_qs = _tanimoto_kernel(x_q, x_s)
        preds = mu + (k_qs @ dual_weights)
        return np.asarray(preds, dtype=np.float64)

    __call__ = predict


class MinMaxTanimotoKriging:
    """Ordinary Kriging baseline using the MinMax (Ruzicka) Morgan count kernel in float64.

    Uses the Best Linear Unbiased Estimator (BLUE) constant mean so predictions
    are strictly shift-equivariant, permutation-invariant, and query-independent.
    """

    def __init__(
        self,
        nugget: float = 1e-2,
        radius: int = 2,
        n_bits: int = 2048,
    ) -> None:
        if nugget <= 0.0:
            raise ValueError(f"nugget must be > 0, got {nugget}")
        self.nugget = float(nugget)
        self.radius = int(radius)
        self.n_bits = int(n_bits)

    def predict(
        self,
        support_smiles: Sequence[str],
        support_y: Sequence[float],
        query_smiles: Sequence[str],
    ) -> np.ndarray:
        """Predict query activities via Ordinary Kriging with MinMax count kernel."""
        if len(query_smiles) == 0:
            return np.empty((0,), dtype=np.float64)
        ordered_smiles, y_s = _canonical_support_order(support_smiles, support_y)
        x_s = _morgan_count_matrix(ordered_smiles, radius=self.radius, n_bits=self.n_bits)
        x_q = _morgan_count_matrix(query_smiles, radius=self.radius, n_bits=self.n_bits)

        k_ss = _minmax_tanimoto_kernel(x_s, x_s)
        k_ss[np.diag_indices_from(k_ss)] += self.nugget

        ones = np.ones((len(y_s),), dtype=np.float64)
        c_inv_ones = np.linalg.solve(k_ss, ones)
        c_inv_y = np.linalg.solve(k_ss, y_s)

        denom = float(ones @ c_inv_ones)
        mu_blue = float((ones @ c_inv_y) / denom) if denom > 0.0 else float(np.mean(y_s))
        residuals = y_s - mu_blue
        alpha_weights = np.linalg.solve(k_ss, residuals)

        k_qs = _minmax_tanimoto_kernel(x_q, x_s)
        preds = mu_blue + (k_qs @ alpha_weights)
        return np.asarray(preds, dtype=np.float64)

    __call__ = predict


class RandomForestSAR:
    """Deterministic float64 Random Forest reference baseline on Morgan fingerprints."""

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
        radius: int = 2,
        n_bits: int = 2048,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.radius = int(radius)
        self.n_bits = int(n_bits)

    def predict(
        self,
        support_smiles: Sequence[str],
        support_y: Sequence[float],
        query_smiles: Sequence[str],
    ) -> np.ndarray:
        """Fit RandomForestRegressor on support Morgan bits and predict query activities."""
        if len(query_smiles) == 0:
            return np.empty((0,), dtype=np.float64)
        ordered_smiles, y_s = _canonical_support_order(support_smiles, support_y)
        x_s = _morgan_bit_matrix(ordered_smiles, radius=self.radius, n_bits=self.n_bits)
        x_q = _morgan_bit_matrix(query_smiles, radius=self.radius, n_bits=self.n_bits)

        rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=1,
        )
        rf.fit(x_s, y_s)
        return np.asarray(rf.predict(x_q), dtype=np.float64)

    __call__ = predict
