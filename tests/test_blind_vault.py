"""Tests for 128-bit salted SHA-256 blind pre-registration vault."""

import json
from pathlib import Path

import pytest

from sar_eval_guard import (
    BlindVaultManifest,
    PredictionCommitment,
    VaultTamperError,
    commit_predictions,
    seal_outcomes,
    verify_and_unseal,
)


SAMPLE_RECORDS = [
    {"compound_id": "CMPD-001", "y": 7.420000, "smiles": "c1ccncc1", "cluster_id": "S1"},
    {"compound_id": "CMPD-002", "y": 8.150000, "smiles": "C1CCC1", "cluster_id": "S1"},
    {"compound_id": "CMPD-003", "y": 6.010000, "smiles": "O=C1CCC(=O)N1", "cluster_id": "S2"},
    {"compound_id": "CMPD-004", "y": 9.050000, "smiles": "c1ccc2ccccc2c1", "cluster_id": "S2"},
]


def test_seal_strips_outcomes_and_uses_128bit_salts(tmp_path: Path) -> None:
    m_path = tmp_path / "manifest.json"
    k_path = tmp_path / "vault.vault-key.json"
    manifest = seal_outcomes(SAMPLE_RECORDS, m_path, k_path, benchmark_name="test-vault")

    assert manifest.salt_bits == 128
    assert manifest.n_records == 4
    assert manifest.verify_integrity() is True

    raw_manifest = m_path.read_text(encoding="utf-8")
    assert "7.42" not in raw_manifest
    assert "8.15" not in raw_manifest
    for entry in manifest.entries:
        assert "y" not in entry
        assert "salt" not in entry
        assert len(entry["commitment_hash"]) == 64

    key_data = json.loads(k_path.read_text(encoding="utf-8"))
    salts = [row["salt"] for row in key_data["entries"]]
    assert all(len(s) == 32 for s in salts)
    assert len(set(salts)) == 4


def test_seal_rejects_resolved_path_collision_before_writing(tmp_path: Path) -> None:
    key = tmp_path / "vault.json"
    key.write_text("existing key", encoding="utf-8")
    with pytest.raises(ValueError, match="different files"):
        seal_outcomes(SAMPLE_RECORDS, tmp_path / "subdir" / ".." / key.name, key)
    assert key.read_text(encoding="utf-8") == "existing key"


def test_full_seal_commit_unseal_roundtrip(tmp_path: Path) -> None:
    m_path = tmp_path / "manifest.json"
    k_path = tmp_path / "key.json"
    c_path = tmp_path / "commit.json"

    seal_outcomes(SAMPLE_RECORDS, m_path, k_path)
    preds = {"CMPD-001": 7.32, "CMPD-002": 8.05, "CMPD-003": 6.21, "CMPD-004": 8.95}
    commit_predictions(m_path, preds, c_path, model_name="ridge-ref")

    report = verify_and_unseal(m_path, k_path, c_path)
    assert report.verified_commitments == 4
    assert report.model_name == "ridge-ref"
    assert report.mae == pytest.approx(0.125, abs=1e-6)
    assert report.pearson_r > 0.99
    assert report.spearman_rho == pytest.approx(1.0, abs=1e-9)


def test_tampered_outcome_in_key_rejected(tmp_path: Path) -> None:
    m_path = tmp_path / "manifest.json"
    k_path = tmp_path / "key.json"
    c_path = tmp_path / "commit.json"

    seal_outcomes(SAMPLE_RECORDS, m_path, k_path)
    commit_predictions(
        m_path,
        {"CMPD-001": 7.4, "CMPD-002": 8.1, "CMPD-003": 6.0, "CMPD-004": 9.0},
        c_path,
    )

    key_data = json.loads(k_path.read_text(encoding="utf-8"))
    key_data["entries"][0]["y"] = 7.420001  # 1e-6 tamper!
    k_path.write_text(json.dumps(key_data), encoding="utf-8")

    with pytest.raises(VaultTamperError, match="SHA-256 outcome commitment mismatch"):
        verify_and_unseal(m_path, k_path, c_path)


def test_tampered_manifest_rejected(tmp_path: Path) -> None:
    m_path = tmp_path / "manifest.json"
    k_path = tmp_path / "key.json"
    c_path = tmp_path / "commit.json"

    seal_outcomes(SAMPLE_RECORDS, m_path, k_path)
    commit_predictions(
        m_path,
        {"CMPD-001": 7.4, "CMPD-002": 8.1, "CMPD-003": 6.0, "CMPD-004": 9.0},
        c_path,
    )

    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["entries"][0]["commitment_hash"] = "0" * 64
    m_path.write_text(json.dumps(m_data), encoding="utf-8")

    with pytest.raises(VaultTamperError, match="BlindVaultManifest"):
        verify_and_unseal(m_path, k_path, c_path)


def test_tampered_prediction_commitment_rejected(tmp_path: Path) -> None:
    m_path = tmp_path / "manifest.json"
    k_path = tmp_path / "key.json"
    c_path = tmp_path / "commit.json"

    seal_outcomes(SAMPLE_RECORDS, m_path, k_path)
    commit_predictions(
        m_path,
        {"CMPD-001": 7.4, "CMPD-002": 8.1, "CMPD-003": 6.0, "CMPD-004": 9.0},
        c_path,
    )

    c_data = json.loads(c_path.read_text(encoding="utf-8"))
    c_data["predictions"][0]["y_pred"] = 7.42
    c_path.write_text(json.dumps(c_data), encoding="utf-8")

    with pytest.raises(VaultTamperError, match="PredictionCommitment"):
        verify_and_unseal(m_path, k_path, c_path)


def test_cherry_picking_missing_or_extra_compounds_rejected(tmp_path: Path) -> None:
    m_path = tmp_path / "manifest.json"
    k_path = tmp_path / "key.json"
    c_path = tmp_path / "commit.json"

    seal_outcomes(SAMPLE_RECORDS, m_path, k_path)

    # Missing CMPD-004 (subset cherry-picking)
    with pytest.raises(VaultTamperError, match="cherry-picking"):
        commit_predictions(
            m_path,
            {"CMPD-001": 7.4, "CMPD-002": 8.1, "CMPD-003": 6.0},
            c_path,
        )

    # Extra unknown compound_id
    with pytest.raises(VaultTamperError, match="cherry-picking"):
        commit_predictions(
            m_path,
            {
                "CMPD-001": 7.4,
                "CMPD-002": 8.1,
                "CMPD-003": 6.0,
                "CMPD-004": 9.0,
                "CMPD-999": 5.0,
            },
            c_path,
        )


def test_cross_vault_commitment_substitution_rejected(tmp_path: Path) -> None:
    m1 = tmp_path / "m1.json"
    k1 = tmp_path / "k1.json"
    m2 = tmp_path / "m2.json"
    k2 = tmp_path / "k2.json"
    c2 = tmp_path / "c2.json"

    seal_outcomes(SAMPLE_RECORDS, m1, k1)
    seal_outcomes(SAMPLE_RECORDS, m2, k2)
    commit_predictions(
        m2,
        {"CMPD-001": 7.4, "CMPD-002": 8.1, "CMPD-003": 6.0, "CMPD-004": 9.0},
        c2,
    )

    with pytest.raises(VaultTamperError, match="vault_id"):
        verify_and_unseal(m1, k1, c2)


def test_duplicate_or_empty_records_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        seal_outcomes([], tmp_path / "m.json", tmp_path / "k.json")
    with pytest.raises(ValueError, match="Duplicate"):
        seal_outcomes(
            [{"compound_id": "A", "y": 1.0}, {"compound_id": "A", "y": 2.0}],
            tmp_path / "m.json",
            tmp_path / "k.json",
        )
    with pytest.raises(ValueError, match="Non-finite"):
        seal_outcomes(
            [{"compound_id": "A", "y": float("nan")}],
            tmp_path / "m.json",
            tmp_path / "k.json",
        )

def test_non_finite_prediction_rejected_on_commit(tmp_path: Path) -> None:
    m_path = tmp_path / "manifest.json"
    k_path = tmp_path / "key.json"
    c_path = tmp_path / "commit.json"
    seal_outcomes(SAMPLE_RECORDS, m_path, k_path)

    with pytest.raises(ValueError, match="Non-finite prediction"):
        commit_predictions(
            m_path,
            {"CMPD-001": float("inf"), "CMPD-002": 8.1, "CMPD-003": 6.0, "CMPD-004": 9.0},
            c_path,
        )
