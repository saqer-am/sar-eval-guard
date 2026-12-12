"""RDKit chemical split firewall preventing connectivity, scaffold, and neighbor leakage."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Sequence

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

ScaffoldMode = Literal["atomic", "generic", "both"]

_LARGEST_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser()


class SplitLeakageError(ValueError):
    """Raised when a train/test split fails one or more chemical firewall gates."""

    def __init__(self, message: str, receipt: SplitAuditReceipt | None = None) -> None:
        super().__init__(message)
        self.receipt = receipt


def _canonical_json(payload: Any) -> str:
    """Serialize an audit payload deterministically for SHA-256 hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    if len(Chem.GetMolFrags(mol)) > 1:
        return _LARGEST_FRAGMENT_CHOOSER.choose(mol)
    return mol


def _parse_molecule(smiles: str, desalt: bool = True) -> Chem.Mol | None:
    """Parse SMILES into an RDKit Mol, optionally selecting the largest fragment."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return _largest_fragment(mol) if desalt else mol


def compute_inchikey14(smiles: str, desalt: bool = True) -> str:
    """Compute the 14-character InChIKey connectivity core for a SMILES string."""
    mol = _parse_molecule(smiles, desalt=desalt)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    inchikey = Chem.MolToInchiKey(mol)
    if not inchikey or len(inchikey) < 14:
        raise ValueError(f"Failed to compute InChIKey for SMILES: {smiles!r}")
    return inchikey[:14]


def compute_murcko_scaffold(
    smiles: str,
    generic: bool = False,
    desalt: bool = True,
) -> str:
    """Compute atomic or generic Bemis-Murcko scaffold SMILES (empty if acyclic)."""
    mol = _parse_molecule(smiles, desalt=desalt)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return ""
    if generic:
        scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    return Chem.MolToSmiles(scaffold, isomericSmiles=False, canonical=True)


def compute_morgan_fp(
    smiles: str,
    radius: int = 2,
    n_bits: int = 2048,
    desalt: bool = True,
) -> DataStructs.ExplicitBitVect:
    """Compute a 2048-bit radius-2 Morgan fingerprint bit vector."""
    mol = _parse_molecule(smiles, desalt=desalt)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    if hasattr(rdFingerprintGenerator, "GetMorganGenerator"):
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        return generator.GetFingerprint(mol)
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


@dataclass(frozen=True)
class SplitAuditReceipt:
    """SHA-256 integrity receipt for a train/test split."""

    passed: bool
    n_train: int
    n_test: int
    train_smiles_sha256: str
    test_smiles_sha256: str
    desalt: bool
    tanimoto_threshold: float
    morgan_radius: int
    morgan_nbits: int
    scaffold_mode: str
    inchikey14_collisions: list[dict[str, Any]]
    scaffold_collisions: list[dict[str, Any]]
    tanimoto_violations: list[dict[str, Any]]
    max_cross_tanimoto: float
    mean_max_cross_tanimoto: float
    invalid_train_smiles: list[dict[str, Any]]
    invalid_test_smiles: list[dict[str, Any]]
    timestamp_utc: str
    receipt_sha256: str

    def _unsigned_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("receipt_sha256", None)
        return payload

    def verify_signature(self) -> bool:
        """Verify that receipt_sha256 matches the canonical audit payload."""
        expected = hashlib.sha256(_canonical_json(self._unsigned_payload()).encode("utf-8")).hexdigest()
        return expected == self.receipt_sha256

    def to_dict(self) -> dict[str, Any]:
        """Convert receipt to a JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize receipt to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: str | Path) -> Path:
        """Write receipt JSON to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> SplitAuditReceipt:
        """Load and deserialize a SplitAuditReceipt from disk."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


class ChemicalSplitFirewall:
    """Three-gate chemical leakage firewall for train/test SAR evaluation splits.

    Gates enforced:
    1. Zero shared 14-character InChIKey connectivity cores (blocks stereoisomer,
       tautomer, and salt-form leakage).
    2. Zero shared non-empty Bemis-Murcko scaffolds (atomic and/or generic
       graph frameworks).
    3. Strictly bounded cross-split Morgan Tanimoto similarity
       (``max_cross_tanimoto < tanimoto_threshold``).
    """

    def __init__(
        self,
        tanimoto_threshold: float = 0.65,
        scaffold_mode: ScaffoldMode = "both",
        morgan_radius: int = 2,
        morgan_nbits: int = 2048,
        desalt: bool = True,
    ) -> None:
        if not 0.0 < tanimoto_threshold <= 1.0:
            raise ValueError(f"tanimoto_threshold must be in (0, 1], got {tanimoto_threshold}")
        if scaffold_mode not in ("atomic", "generic", "both"):
            raise ValueError(
                f"scaffold_mode must be 'atomic', 'generic', or 'both', got {scaffold_mode!r}"
            )
        self.tanimoto_threshold = float(tanimoto_threshold)
        self.scaffold_mode: ScaffoldMode = scaffold_mode
        self.morgan_radius = int(morgan_radius)
        self.morgan_nbits = int(morgan_nbits)
        self.desalt = bool(desalt)

    def _featurize(
        self,
        smiles_list: Sequence[str],
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        str,
    ]:
        valid: list[dict[str, Any]] = []
        invalid: list[dict[str, Any]] = []
        canonical_smiles: list[str] = []
        generator = (
            rdFingerprintGenerator.GetMorganGenerator(
                radius=self.morgan_radius,
                fpSize=self.morgan_nbits,
            )
            if hasattr(rdFingerprintGenerator, "GetMorganGenerator")
            else None
        )

        for idx, raw_smi in enumerate(smiles_list):
            mol = _parse_molecule(raw_smi, desalt=False)
            if mol is None:
                canonical_smiles.append(raw_smi)
                invalid.append({"index": idx, "smiles": raw_smi})
                continue

            # Bind every input in order, including fragments discarded during desalting.
            canonical_smiles.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
            if self.desalt:
                mol = _largest_fragment(mol)

            inchikey = Chem.MolToInchiKey(mol)
            if not inchikey or len(inchikey) < 14:
                invalid.append({"index": idx, "smiles": raw_smi})
                continue

            atomic_scaff = ""
            generic_scaff = ""
            scaff_mol = MurckoScaffold.GetScaffoldForMol(mol)
            if scaff_mol is not None and scaff_mol.GetNumAtoms() > 0:
                if self.scaffold_mode in ("atomic", "both"):
                    atomic_scaff = Chem.MolToSmiles(scaff_mol, isomericSmiles=False, canonical=True)
                if self.scaffold_mode in ("generic", "both"):
                    gen_mol = MurckoScaffold.MakeScaffoldGeneric(scaff_mol)
                    generic_scaff = Chem.MolToSmiles(gen_mol, isomericSmiles=False, canonical=True)

            fp = (
                generator.GetFingerprint(mol)
                if generator is not None
                else AllChem.GetMorganFingerprintAsBitVect(
                    mol, self.morgan_radius, nBits=self.morgan_nbits
                )
            )
            valid.append(
                {
                    "index": idx,
                    "smiles": raw_smi,
                    "inchikey14": inchikey[:14],
                    "atomic_scaffold": atomic_scaff,
                    "generic_scaffold": generic_scaff,
                    "fp": fp,
                }
            )
        digest = hashlib.sha256(_canonical_json(canonical_smiles).encode("utf-8")).hexdigest()
        return valid, invalid, digest

    def audit(
        self,
        train_smiles: Sequence[str],
        test_smiles: Sequence[str],
        strict: bool = True,
    ) -> SplitAuditReceipt:
        """Audit a train/test SMILES split across all three chemical gates."""
        train_records, invalid_train, train_digest = self._featurize(train_smiles)
        test_records, invalid_test, test_digest = self._featurize(test_smiles)

        # Gate 1: InChIKey-14 connectivity core overlap
        train_ik: dict[str, list[dict[str, Any]]] = defaultdict(list)
        test_ik: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in train_records:
            train_ik[rec["inchikey14"]].append(rec)
        for rec in test_records:
            test_ik[rec["inchikey14"]].append(rec)

        inchikey14_collisions: list[dict[str, Any]] = []
        for ik14 in sorted(set(train_ik).intersection(test_ik)):
            inchikey14_collisions.append(
                {
                    "inchikey14": ik14,
                    "train_indices": [r["index"] for r in train_ik[ik14]],
                    "test_indices": [r["index"] for r in test_ik[ik14]],
                    "train_smiles": [r["smiles"] for r in train_ik[ik14]],
                    "test_smiles": [r["smiles"] for r in test_ik[ik14]],
                }
            )

        # Gate 2: Bemis-Murcko scaffold overlap (atomic and/or generic)
        scaffold_collisions: list[dict[str, Any]] = []
        scaffold_fields: list[tuple[str, str]] = []
        if self.scaffold_mode in ("atomic", "both"):
            scaffold_fields.append(("atomic", "atomic_scaffold"))
        if self.scaffold_mode in ("generic", "both"):
            scaffold_fields.append(("generic", "generic_scaffold"))

        for scaff_type, field_name in scaffold_fields:
            train_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
            test_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in train_records:
                if rec[field_name]:
                    train_sc[rec[field_name]].append(rec)
            for rec in test_records:
                if rec[field_name]:
                    test_sc[rec[field_name]].append(rec)
            for scaff_smi in sorted(set(train_sc).intersection(test_sc)):
                scaffold_collisions.append(
                    {
                        "scaffold_type": scaff_type,
                        "scaffold_smiles": scaff_smi,
                        "train_indices": [r["index"] for r in train_sc[scaff_smi]],
                        "test_indices": [r["index"] for r in test_sc[scaff_smi]],
                    }
                )

        # Gate 3: Cross-split Morgan Tanimoto similarity
        tanimoto_violations: list[dict[str, Any]] = []
        max_cross = 0.0
        per_test_max: list[float] = []
        train_fps = [r["fp"] for r in train_records]

        if train_fps and test_records:
            for t_rec in test_records:
                sims = DataStructs.BulkTanimotoSimilarity(t_rec["fp"], train_fps)
                best_sim = max(sims)
                per_test_max.append(float(best_sim))
                if best_sim > max_cross:
                    max_cross = float(best_sim)
                for train_pos, sim in enumerate(sims):
                    if sim >= self.tanimoto_threshold:
                        tr_rec = train_records[train_pos]
                        tanimoto_violations.append(
                            {
                                "test_index": t_rec["index"],
                                "train_index": tr_rec["index"],
                                "test_smiles": t_rec["smiles"],
                                "train_smiles": tr_rec["smiles"],
                                "tanimoto": round(float(sim), 6),
                            }
                        )

        mean_max_cross = (
            round(sum(per_test_max) / len(per_test_max), 6) if per_test_max else 0.0
        )
        max_cross_rounded = round(max_cross, 6)

        passed = (
            len(invalid_train) == 0
            and len(invalid_test) == 0
            and len(inchikey14_collisions) == 0
            and len(scaffold_collisions) == 0
            and len(tanimoto_violations) == 0
            and (len(train_records) > 0 and len(test_records) > 0)
        )

        unsigned_payload = {
            "passed": passed,
            "n_train": len(train_smiles),
            "n_test": len(test_smiles),
            "train_smiles_sha256": train_digest,
            "test_smiles_sha256": test_digest,
            "desalt": self.desalt,
            "tanimoto_threshold": self.tanimoto_threshold,
            "morgan_radius": self.morgan_radius,
            "morgan_nbits": self.morgan_nbits,
            "scaffold_mode": self.scaffold_mode,
            "inchikey14_collisions": inchikey14_collisions,
            "scaffold_collisions": scaffold_collisions,
            "tanimoto_violations": tanimoto_violations,
            "max_cross_tanimoto": max_cross_rounded,
            "mean_max_cross_tanimoto": mean_max_cross,
            "invalid_train_smiles": invalid_train,
            "invalid_test_smiles": invalid_test,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        digest = hashlib.sha256(_canonical_json(unsigned_payload).encode("utf-8")).hexdigest()
        receipt = SplitAuditReceipt(**unsigned_payload, receipt_sha256=digest)

        if strict and not passed:
            reasons: list[str] = []
            if invalid_train or invalid_test:
                reasons.append(
                    f"invalid SMILES (train={len(invalid_train)}, test={len(invalid_test)})"
                )
            if not train_records or not test_records:
                reasons.append("empty train or test split")
            if inchikey14_collisions:
                reasons.append(f"{len(inchikey14_collisions)} InChIKey-14 collision(s)")
            if scaffold_collisions:
                reasons.append(f"{len(scaffold_collisions)} Bemis-Murcko scaffold collision(s)")
            if tanimoto_violations:
                reasons.append(
                    f"{len(tanimoto_violations)} Tanimoto violation(s) >= {self.tanimoto_threshold:.2f} "
                    f"(max={max_cross_rounded:.4f})"
                )
            raise SplitLeakageError(
                "ChemicalSplitFirewall rejected split: " + "; ".join(reasons),
                receipt=receipt,
            )

        return receipt
