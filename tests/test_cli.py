"""CLI integration tests for `sar-guard` subcommands."""

import json
from pathlib import Path

import pytest

from sar_eval_guard import PredictionCommitment
from sar_eval_guard.cli import main


def test_cli_audit_split_pass_and_fail(tmp_path: Path, capsys) -> None:
    train_csv = tmp_path / "train.csv"
    test_clean_csv = tmp_path / "test_clean.csv"
    test_leak_csv = tmp_path / "test_leak.csv"
    receipt_out = tmp_path / "receipt.json"

    train_csv.write_text("smiles\nc1ccncc1\nCC(=O)Oc1ccccc1C(=O)O\n", encoding="utf-8")
    test_clean_csv.write_text("smiles\nC1CCC1\nO=C1CCC(=O)N1\n", encoding="utf-8")
    test_leak_csv.write_text("smiles\nOc1ccccn1\nc1ccncc1\n", encoding="utf-8")

    rc_pass = main(
        [
            "audit-split",
            "--train",
            str(train_csv),
            "--test",
            str(test_clean_csv),
            "--out",
            str(receipt_out),
        ]
    )
    assert rc_pass == 0
    assert json.loads(receipt_out.read_text(encoding="utf-8"))["passed"] is True
    capsys.readouterr()

    rc_fail = main(
        [
            "audit-split",
            "--train",
            str(train_csv),
            "--test",
            str(test_leak_csv),
        ]
    )
    assert rc_fail == 2
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False


def test_cli_seal_commit_unseal_roundtrip(tmp_path: Path, capsys) -> None:
    outcomes_csv = tmp_path / "outcomes.csv"
    preds_csv = tmp_path / "preds.csv"
    manifest = tmp_path / "manifest.json"
    key = tmp_path / "key.json"
    commit = tmp_path / "commit.json"
    report_out = tmp_path / "report.json"

    outcomes_csv.write_text(
        "compound_id,y,smiles,cluster_id\nC1,7.5,c1ccncc1,A\nC2,8.5,C1CCC1,B\n",
        encoding="utf-8",
    )
    preds_csv.write_text(
        "compound_id,y_pred,y_lo,y_hi\nC2,8.6,8.2,9.0\nC1,7.4,7.1,7.7\n", encoding="utf-8"
    )

    assert main(["seal", "--input", str(outcomes_csv), "--manifest", str(manifest), "--key", str(key)]) == 0
    capsys.readouterr()

    assert (
        main(
            [
                "commit",
                "--manifest",
                str(manifest),
                "--predictions",
                str(preds_csv),
                "--out",
                str(commit),
                "--model-name",
                "cli-test-model",
            ]
        )
        == 0
    )
    capsys.readouterr()
    locked = PredictionCommitment.load(commit)
    assert locked.predictions == [
        {"compound_id": "C1", "y_pred": 7.4, "y_lo": 7.1, "y_hi": 7.7},
        {"compound_id": "C2", "y_pred": 8.6, "y_lo": 8.2, "y_hi": 9.0},
    ]
    assert locked.verify_integrity()
    locked.predictions[0]["y_lo"] = 0.0
    assert not locked.verify_integrity()

    assert (
        main(
            [
                "unseal",
                "--manifest",
                str(manifest),
                "--key",
                str(key),
                "--commitment",
                str(commit),
                "--out",
                str(report_out),
            ]
        )
        == 0
    )
    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["verified_commitments"] == 2
    assert abs(report["mae"] - 0.1) < 1e-6


@pytest.mark.parametrize("command", ["seal", "commit"])
def test_cli_rejects_duplicate_compound_ids_before_writing(tmp_path: Path, command: str) -> None:
    rows = tmp_path / "rows.csv"
    rows.write_text("id,y,y_pred\nA,1,1.1\n A ,2,2.2\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "output.json"
    args = [command, "--id-col", "id", "--manifest", str(manifest)]
    if command == "seal":
        args.extend(["--input", str(rows), "--key", str(output)])
    else:
        args.extend(["--predictions", str(rows), "--out", str(output)])
    with pytest.raises(ValueError, match="Duplicate compound_id"):
        main(args)
    assert not manifest.exists() and not output.exists()


def test_cli_check_contracts_verified_passes(capsys) -> None:
    rc = main(["check-contracts", "--model", "verified"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["models"]["ridge"]["passed"] is True
    assert payload["models"]["kriging"]["passed"] is True


def test_cli_check_contracts_rf_detects_shift_violation(capsys) -> None:
    rc = main(["check-contracts", "--model", "rf"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
