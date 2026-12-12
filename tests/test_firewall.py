"""Tests for ChemicalSplitFirewall across InChIKey-14, Murcko scaffolds, and Tanimoto gates."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from sar_eval_guard import (
    ChemicalSplitFirewall,
    SplitAuditReceipt,
    SplitLeakageError,
    compute_inchikey14,
    compute_murcko_scaffold,
)


CLEAN_TRAIN = [
    "c1ccncc1",                  # pyridine
    "CC(=O)Oc1ccccc1C(=O)O",     # aspirin
    "c1ccc2ccccc2c1",            # naphthalene
]

CLEAN_TEST = [
    "C1CCC1",                    # cyclobutane (4-membered ring)
    "c1cnc[nH]1",                # imidazole (5-membered heteroaromatic)
    "O=C1CCC(=O)N1",             # succinimide (5-membered lactam)
]


def test_clean_split_passes_all_gates_and_verifies_receipt() -> None:
    fw = ChemicalSplitFirewall(tanimoto_threshold=0.65, scaffold_mode="both")
    receipt = fw.audit(CLEAN_TRAIN, CLEAN_TEST, strict=True)
    assert receipt.passed is True
    assert receipt.n_train == 3
    assert receipt.n_test == 3
    assert receipt.max_cross_tanimoto < 0.65
    assert len(receipt.inchikey14_collisions) == 0
    assert len(receipt.scaffold_collisions) == 0
    assert len(receipt.tanimoto_violations) == 0
    assert receipt.verify_signature() is True


def test_receipt_save_load_and_tamper_detection(tmp_path: Path) -> None:
    fw = ChemicalSplitFirewall()
    receipt = fw.audit(CLEAN_TRAIN, CLEAN_TEST)
    out = receipt.save(tmp_path / "receipt.json")
    loaded = SplitAuditReceipt.load(out)
    assert loaded.verify_signature() is True

    raw = json.loads(out.read_text(encoding="utf-8"))
    raw["max_cross_tanimoto"] = 0.01
    out.write_text(json.dumps(raw), encoding="utf-8")
    tampered = SplitAuditReceipt.load(out)
    assert tampered.verify_signature() is False


def test_receipt_binds_ordered_canonical_inputs_and_configuration() -> None:
    fw = ChemicalSplitFirewall()
    train = ["CCO", "CCN"]
    receipt = fw.audit(train, CLEAN_TEST)
    equivalent = fw.audit(["OCC", "NCC"], CLEAN_TEST)
    reordered = fw.audit(train[::-1], CLEAN_TEST[::-1])
    salted = fw.audit(["CCO.[Na+]", "CCN"], CLEAN_TEST)

    assert receipt.train_smiles_sha256 == equivalent.train_smiles_sha256
    assert receipt.train_smiles_sha256 != salted.train_smiles_sha256
    assert receipt.train_smiles_sha256 != reordered.train_smiles_sha256
    assert receipt.test_smiles_sha256 != reordered.test_smiles_sha256
    assert receipt.verify_signature()
    assert not replace(receipt, train_smiles_sha256=reordered.train_smiles_sha256).verify_signature()
    assert not replace(receipt, test_smiles_sha256=reordered.test_smiles_sha256).verify_signature()
    assert not replace(receipt, desalt=False).verify_signature()
    assert not replace(receipt, scaffold_mode="atomic").verify_signature()


def test_stereoisomer_inchikey14_leak_blocked() -> None:
    fw = ChemicalSplitFirewall()
    with pytest.raises(SplitLeakageError) as exc_info:
        fw.audit(["C[C@H](N)C(=O)O"], ["C[C@@H](N)C(=O)O"], strict=True)
    receipt = exc_info.value.receipt
    assert receipt is not None
    assert receipt.passed is False
    assert len(receipt.inchikey14_collisions) == 1
    assert receipt.inchikey14_collisions[0]["inchikey14"] == compute_inchikey14("C[C@H](N)C(=O)O")


def test_tautomer_inchikey14_leak_blocked() -> None:
    fw = ChemicalSplitFirewall()
    # 2-hydroxypyridine vs 2-pyridone share identical InChIKey-14 connectivity core
    with pytest.raises(SplitLeakageError) as exc_info:
        fw.audit(["Oc1ccccn1"], ["O=c1cccc[nH]1"], strict=True)
    receipt = exc_info.value.receipt
    assert receipt is not None
    assert len(receipt.inchikey14_collisions) == 1


def test_salt_form_inchikey14_leak_blocked() -> None:
    fw = ChemicalSplitFirewall(desalt=True)
    with pytest.raises(SplitLeakageError) as exc_info:
        fw.audit(["CC(C)Cc1ccc(C(C)C(=O)O)cc1"], ["CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Na+]"])
    assert exc_info.value.receipt is not None
    assert len(exc_info.value.receipt.inchikey14_collisions) == 1


def test_atomic_bemis_murcko_scaffold_leak_blocked() -> None:
    fw = ChemicalSplitFirewall(tanimoto_threshold=0.95, scaffold_mode="atomic")
    # Distinct substituents on identical diphenylamide Murcko scaffold
    train = ["CCc1ccc(C(=O)Nc2ccc(Cl)cc2)cc1"]
    test = ["O=C(Nc1ccc(F)cc1)c1ccc(Br)cc1"]
    assert compute_murcko_scaffold(train[0]) == compute_murcko_scaffold(test[0])
    with pytest.raises(SplitLeakageError) as exc_info:
        fw.audit(train, test, strict=True)
    receipt = exc_info.value.receipt
    assert receipt is not None
    assert any(c["scaffold_type"] == "atomic" for c in receipt.scaffold_collisions)


def test_generic_bemis_murcko_scaffold_leak_blocked() -> None:
    # Benzene vs cyclohexane have different atomic scaffolds, same generic 6-ring graph
    train = ["c1ccccc1"]
    test = ["C1CCCCC1"]

    fw_atomic = ChemicalSplitFirewall(tanimoto_threshold=0.95, scaffold_mode="atomic")
    assert fw_atomic.audit(train, test, strict=True).passed is True

    fw_both = ChemicalSplitFirewall(tanimoto_threshold=0.95, scaffold_mode="both")
    with pytest.raises(SplitLeakageError) as exc_info:
        fw_both.audit(train, test, strict=True)
    receipt = exc_info.value.receipt
    assert receipt is not None
    assert any(c["scaffold_type"] == "generic" for c in receipt.scaffold_collisions)


def test_tanimoto_cousin_rejected_without_scaffold_collision() -> None:
    # Naphthalene vs 2-methylnaphthalene share scaffold, so use benzofuran vs benzothiophene
    # or check a strict threshold against two distinct scaffolds with moderate similarity
    fw = ChemicalSplitFirewall(tanimoto_threshold=0.25, scaffold_mode="atomic")
    # Biphenyl vs 4-phenylpyridine (distinct atomic scaffolds, high structural similarity)
    train = ["c1ccc(-c2ccccc2)cc1"]
    test = ["c1ccc(-c2ccncc2)cc1"]
    receipt = fw.audit(train, test, strict=False)
    assert receipt.passed is False
    assert len(receipt.tanimoto_violations) == 1
    assert receipt.max_cross_tanimoto >= 0.25


def test_invalid_smiles_rejected() -> None:
    fw = ChemicalSplitFirewall()
    with pytest.raises(SplitLeakageError) as exc_info:
        fw.audit(["not_a_smiles"], CLEAN_TEST, strict=True)
    receipt = exc_info.value.receipt
    assert receipt is not None
    assert len(receipt.invalid_train_smiles) == 1


def test_invalid_firewall_configuration_raises() -> None:
    with pytest.raises(ValueError):
        ChemicalSplitFirewall(tanimoto_threshold=0.0)
    with pytest.raises(ValueError):
        ChemicalSplitFirewall(scaffold_mode="invalid")  # type: ignore[arg-type]

def test_acyclic_molecules_do_not_falsely_collide_on_empty_scaffold() -> None:
    fw = ChemicalSplitFirewall(tanimoto_threshold=0.65, scaffold_mode="both")
    receipt = fw.audit(["CCOCCO", "CC(=O)N"], ["CCCCCC(=O)O", "NCCO"], strict=True)
    assert receipt.passed is True
    assert receipt.scaffold_collisions == []


def test_empty_split_rejected_strict() -> None:
    fw = ChemicalSplitFirewall()
    with pytest.raises(SplitLeakageError, match="empty train or test split"):
        fw.audit([], CLEAN_TEST, strict=True)
