"""128-bit salted SHA-256 blind pre-registration vault for SAR evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import secrets
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr


class VaultTamperError(ValueError):
    """Raised when manifest, key, or prediction commitment integrity checks fail."""


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_outcome_commitment(compound_id: str, salt: str, y: float) -> str:
    """Compute SHA256(f'{compound_id}|{salt}|{y:.6f}') commitment digest."""
    if not isinstance(compound_id, str) or not compound_id:
        raise ValueError("compound_id must be a non-empty string")
    if not isinstance(salt, str) or len(salt) != 32:
        raise ValueError("salt must be a 128-bit (32-char) hex string")
    y_val = float(y)
    if not math.isfinite(y_val):
        raise ValueError(f"Outcome value must be finite, got {y!r}")
    payload = f"{compound_id}|{salt}|{y_val:.6f}"
    return _sha256_hex(payload)


@dataclass(frozen=True)
class BlindVaultManifest:
    """Public pre-registration manifest (true outcomes and salts stripped)."""

    vault_id: str
    benchmark_name: str
    created_utc: str
    n_records: int
    salt_bits: int
    hash_spec: str
    entries: list[dict[str, Any]]
    metadata: dict[str, Any]
    manifest_sha256: str

    def _unsigned_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("manifest_sha256", None)
        return payload

    def verify_integrity(self) -> bool:
        """Verify that manifest_sha256 matches the canonical manifest payload."""
        expected = _sha256_hex(_canonical_json(self._unsigned_payload()))
        return hmac.compare_digest(expected, self.manifest_sha256)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> BlindVaultManifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class PredictionCommitment:
    """Timestamped cryptographic prediction commitment locked prior to unsealing."""

    vault_id: str
    manifest_sha256: str
    model_name: str
    committed_utc: str
    n_predictions: int
    predictions: list[dict[str, Any]]
    metadata: dict[str, Any]
    predictions_sha256: str

    def _unsigned_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("predictions_sha256", None)
        return payload

    def verify_integrity(self) -> bool:
        """Verify that predictions_sha256 matches the canonical commitment payload."""
        expected = _sha256_hex(_canonical_json(self._unsigned_payload()))
        return hmac.compare_digest(expected, self.predictions_sha256)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> PredictionCommitment:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class UnsealedVaultReport:
    """Verified blind evaluation report returned by verify_and_unseal()."""

    vault_id: str
    benchmark_name: str
    model_name: str
    n_records: int
    verified_commitments: int
    committed_utc: str
    unsealed_utc: str
    rmse: float
    crmse: float
    mae: float
    pearson_r: float
    spearman_rho: float
    compound_ids: list[str]
    y_true: list[float]
    y_pred: list[float]
    cluster_ids: list[str]
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def seal_outcomes(
    records: Sequence[Mapping[str, Any]],
    manifest_path: str | Path,
    key_path: str | Path,
    *,
    benchmark_name: str = "blind-sar-eval",
    metadata: dict[str, Any] | None = None,
) -> BlindVaultManifest:
    """Seal ground-truth outcomes into a public manifest + private 128-bit salt key file.

    Each input record must provide ``compound_id`` (str) and ``y`` (float). Optional
    public fields ``smiles`` and ``cluster_id`` are preserved in the manifest if given.
    True ``y`` values and 128-bit CSPRNG salts are strictly excluded from the manifest.
    """
    if Path(manifest_path).resolve() == Path(key_path).resolve():
        raise ValueError("manifest_path and key_path must be different files")
    if not records:
        raise ValueError("Cannot seal an empty record sequence")

    seen_ids: set[str] = set()
    public_entries: list[dict[str, Any]] = []
    private_entries: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if "compound_id" not in rec or "y" not in rec:
            raise ValueError(f"Record at index {idx} must include 'compound_id' and 'y'")
        cid = str(rec["compound_id"]).strip()
        if not cid:
            raise ValueError(f"Empty compound_id at index {idx}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate compound_id {cid!r} in vault records")
        seen_ids.add(cid)

        y_val = float(rec["y"])
        if not math.isfinite(y_val):
            raise ValueError(f"Non-finite outcome y={rec['y']!r} for compound_id={cid!r}")

        salt = secrets.token_hex(16)  # 128-bit CSPRNG hex salt (32 hex chars)
        commitment_hash = compute_outcome_commitment(cid, salt, y_val)

        pub_entry: dict[str, Any] = {
            "index": idx,
            "compound_id": cid,
            "commitment_hash": commitment_hash,
        }
        if "smiles" in rec and rec["smiles"] is not None:
            pub_entry["smiles"] = str(rec["smiles"])
        if "cluster_id" in rec and rec["cluster_id"] is not None:
            pub_entry["cluster_id"] = str(rec["cluster_id"])
        public_entries.append(pub_entry)

        private_entries.append(
            {
                "index": idx,
                "compound_id": cid,
                "salt": salt,
                "y": y_val,
                "y_locked": f"{y_val:.6f}",
            }
        )

    vault_id = secrets.token_hex(16)
    created_utc = datetime.now(timezone.utc).isoformat()
    meta = dict(metadata) if metadata is not None else {}

    unsigned_manifest = {
        "vault_id": vault_id,
        "benchmark_name": benchmark_name,
        "created_utc": created_utc,
        "n_records": len(public_entries),
        "salt_bits": 128,
        "hash_spec": "SHA256(f'{compound_id}|{salt}|{y:.6f}')",
        "entries": public_entries,
        "metadata": meta,
    }
    manifest_sha256 = _sha256_hex(_canonical_json(unsigned_manifest))
    manifest = BlindVaultManifest(**unsigned_manifest, manifest_sha256=manifest_sha256)
    manifest.save(manifest_path)

    key_payload = {
        "vault_id": vault_id,
        "benchmark_name": benchmark_name,
        "created_utc": created_utc,
        "manifest_sha256": manifest_sha256,
        "entries": private_entries,
    }
    key_file = Path(key_path)
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text(json.dumps(key_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return manifest


def commit_predictions(
    manifest_path: str | Path,
    predictions: Mapping[str, float] | Sequence[Mapping[str, Any]],
    commitment_path: str | Path,
    *,
    model_name: str = "unnamed-model",
    metadata: dict[str, Any] | None = None,
) -> PredictionCommitment:
    """Lock a complete, timestamped prediction vector against a BlindVaultManifest."""
    manifest = BlindVaultManifest.load(manifest_path)
    if not manifest.verify_integrity():
        raise VaultTamperError("BlindVaultManifest failed SHA-256 integrity verification")

    expected_ids = [entry["compound_id"] for entry in manifest.entries]
    expected_set = set(expected_ids)

    pred_map: dict[str, dict[str, Any]] = {}
    if isinstance(predictions, Mapping):
        for cid, val in predictions.items():
            cid_str = str(cid).strip()
            y_pred = float(val)
            if not math.isfinite(y_pred):
                raise ValueError(f"Non-finite prediction {val!r} for compound_id={cid_str!r}")
            pred_map[cid_str] = {"compound_id": cid_str, "y_pred": y_pred}
    else:
        for idx, row in enumerate(predictions):
            if "compound_id" not in row or "y_pred" not in row:
                raise ValueError(f"Prediction row {idx} must include 'compound_id' and 'y_pred'")
            cid_str = str(row["compound_id"]).strip()
            if cid_str in pred_map:
                raise VaultTamperError(f"Duplicate prediction for compound_id={cid_str!r}")
            y_pred = float(row["y_pred"])
            if not math.isfinite(y_pred):
                raise ValueError(f"Non-finite prediction {row['y_pred']!r} for {cid_str!r}")
            item: dict[str, Any] = {"compound_id": cid_str, "y_pred": y_pred}
            for column in ("y_lo", "y_hi", "q_lo", "q_hi"):
                if column in row:
                    bound = float(row[column])
                    if not math.isfinite(bound):
                        raise ValueError(f"Non-finite {column} for compound_id={cid_str!r}")
                    item[column] = bound
            pred_map[cid_str] = item

    provided_set = set(pred_map.keys())
    missing = sorted(expected_set - provided_set)
    extra = sorted(provided_set - expected_set)
    if missing or extra:
        raise VaultTamperError(
            f"Prediction commitment rejected (cherry-picking/mismatch): "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    ordered_predictions = [pred_map[cid] for cid in expected_ids]
    committed_utc = datetime.now(timezone.utc).isoformat()
    meta = dict(metadata) if metadata is not None else {}

    unsigned_commitment = {
        "vault_id": manifest.vault_id,
        "manifest_sha256": manifest.manifest_sha256,
        "model_name": model_name,
        "committed_utc": committed_utc,
        "n_predictions": len(ordered_predictions),
        "predictions": ordered_predictions,
        "metadata": meta,
    }
    predictions_sha256 = _sha256_hex(_canonical_json(unsigned_commitment))
    commitment = PredictionCommitment(
        **unsigned_commitment,
        predictions_sha256=predictions_sha256,
    )
    commitment.save(commitment_path)
    return commitment


def verify_and_unseal(
    manifest_path: str | Path,
    key_path: str | Path,
    commitment_path: str | Path,
) -> UnsealedVaultReport:
    """Verify manifest, commitment, and every 128-bit salted SHA-256 hash before scoring."""
    manifest = BlindVaultManifest.load(manifest_path)
    if not manifest.verify_integrity():
        raise VaultTamperError("BlindVaultManifest failed SHA-256 integrity check")

    commitment = PredictionCommitment.load(commitment_path)
    if not commitment.verify_integrity():
        raise VaultTamperError("PredictionCommitment failed SHA-256 integrity check")

    if not hmac.compare_digest(commitment.vault_id, manifest.vault_id):
        raise VaultTamperError("PredictionCommitment vault_id does not match BlindVaultManifest")
    if not hmac.compare_digest(commitment.manifest_sha256, manifest.manifest_sha256):
        raise VaultTamperError("PredictionCommitment manifest_sha256 does not match manifest")

    key_data = json.loads(Path(key_path).read_text(encoding="utf-8"))
    if key_data.get("vault_id") != manifest.vault_id:
        raise VaultTamperError("Vault key file vault_id does not match BlindVaultManifest")

    key_entries = {row["compound_id"]: row for row in key_data.get("entries", [])}
    pred_entries = {row["compound_id"]: row for row in commitment.predictions}
    manifest_ids = [entry["compound_id"] for entry in manifest.entries]

    if len(key_entries) != len(manifest.entries) or set(key_entries) != set(manifest_ids):
        raise VaultTamperError("Vault key entries do not match manifest compound_ids")
    if len(pred_entries) != len(manifest.entries) or set(pred_entries) != set(manifest_ids):
        raise VaultTamperError("Prediction entries do not match manifest compound_ids")

    compound_ids: list[str] = []
    y_true_list: list[float] = []
    y_pred_list: list[float] = []
    cluster_ids: list[str] = []

    for m_entry in manifest.entries:
        cid = m_entry["compound_id"]
        k_entry = key_entries[cid]
        p_entry = pred_entries[cid]

        salt = k_entry["salt"]
        y_true = float(k_entry["y"])
        recomputed_hash = compute_outcome_commitment(cid, salt, y_true)
        if not hmac.compare_digest(recomputed_hash, m_entry["commitment_hash"]):
            raise VaultTamperError(
                f"SHA-256 outcome commitment mismatch for compound_id={cid!r} "
                "(tampered outcome, salt, or manifest)"
            )

        y_pred = float(p_entry["y_pred"])
        if not math.isfinite(y_pred):
            raise VaultTamperError(f"Non-finite predicted value for compound_id={cid!r}")

        compound_ids.append(cid)
        y_true_list.append(y_true)
        y_pred_list.append(y_pred)
        cluster_ids.append(str(m_entry.get("cluster_id", "default")))

    yt = np.asarray(y_true_list, dtype=np.float64)
    yp = np.asarray(y_pred_list, dtype=np.float64)
    diff = yp - yt
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    centered_diff = (yp - np.mean(yp)) - (yt - np.mean(yt))
    crmse = float(np.sqrt(np.mean(centered_diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    if len(yt) >= 2 and np.std(yt) > 0.0 and np.std(yp) > 0.0:
        r_val = float(pearsonr(yt, yp).statistic)
        rho_val = float(spearmanr(yt, yp).statistic)
    else:
        r_val = 0.0
        rho_val = 0.0

    unsealed_utc = datetime.now(timezone.utc).isoformat()
    report_payload = {
        "vault_id": manifest.vault_id,
        "benchmark_name": manifest.benchmark_name,
        "model_name": commitment.model_name,
        "n_records": len(compound_ids),
        "verified_commitments": len(compound_ids),
        "committed_utc": commitment.committed_utc,
        "unsealed_utc": unsealed_utc,
        "rmse": round(rmse, 8),
        "crmse": round(crmse, 8),
        "mae": round(mae, 8),
        "pearson_r": round(r_val, 8),
        "spearman_rho": round(rho_val, 8),
        "compound_ids": compound_ids,
        "y_true": y_true_list,
        "y_pred": y_pred_list,
        "cluster_ids": cluster_ids,
    }
    report_sha256 = _sha256_hex(_canonical_json(report_payload))
    return UnsealedVaultReport(**report_payload, report_sha256=report_sha256)
