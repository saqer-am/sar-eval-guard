"""Command-line interface (`sar-guard`) for chemical split auditing, vaulting, and contracts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Iterator, Sequence

from .baselines import LocalTanimotoRidge, MinMaxTanimotoKriging, RandomForestSAR
from .blind_vault import commit_predictions, seal_outcomes, verify_and_unseal
from .contracts import verify_model_contracts
from .firewall import ChemicalSplitFirewall, SplitLeakageError


def _load_records(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(item) for item in raw]
        if isinstance(raw, dict) and "records" in raw:
            return [dict(item) for item in raw["records"]]
        raise ValueError(f"Unsupported JSON structure in {file_path}")
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    raise ValueError(f"Unsupported input file extension {suffix!r}; expected .csv or .json")


def _cmd_audit_split(args: argparse.Namespace) -> int:
    train_rows = _load_records(args.train)
    test_rows = _load_records(args.test)
    train_smiles = [str(r[args.smiles_col]) for r in train_rows]
    test_smiles = [str(r[args.smiles_col]) for r in test_rows]

    fw = ChemicalSplitFirewall(
        tanimoto_threshold=args.tanimoto_threshold,
        scaffold_mode=args.scaffold_mode,
    )
    try:
        receipt = fw.audit(train_smiles, test_smiles, strict=not args.non_strict)
        exit_code = 0
    except SplitLeakageError as exc:
        receipt = exc.receipt
        exit_code = 2

    if receipt is not None:
        if args.out:
            receipt.save(args.out)
        print(receipt.to_json())
    return exit_code


def _unique_rows(path: str | Path, id_col: str) -> Iterator[tuple[str, dict[str, Any]]]:
    seen: set[str] = set()
    for row in _load_records(path):
        compound_id = str(row[id_col]).strip() if row[id_col] is not None else ""
        if not compound_id:
            raise ValueError("Empty compound_id")
        if compound_id in seen:
            raise ValueError(f"Duplicate compound_id {compound_id!r}")
        seen.add(compound_id)
        yield compound_id, row


def _cmd_seal(args: argparse.Namespace) -> int:
    records: list[dict[str, Any]] = []
    for compound_id, row in _unique_rows(args.input, args.id_col):
        rec: dict[str, Any] = {
            "compound_id": compound_id,
            "y": float(row[args.y_col]),
        }
        if args.smiles_col in row and row[args.smiles_col] not in (None, ""):
            rec["smiles"] = str(row[args.smiles_col])
        if args.cluster_col in row and row[args.cluster_col] not in (None, ""):
            rec["cluster_id"] = str(row[args.cluster_col])
        records.append(rec)

    manifest = seal_outcomes(
        records,
        manifest_path=args.manifest,
        key_path=args.key,
        benchmark_name=args.benchmark_name,
    )
    print(
        json.dumps(
            {
                "status": "sealed",
                "vault_id": manifest.vault_id,
                "n_records": manifest.n_records,
                "manifest_sha256": manifest.manifest_sha256,
                "manifest_path": str(args.manifest),
                "key_path": str(args.key),
            },
            indent=2,
        )
    )
    return 0


def _cmd_commit(args: argparse.Namespace) -> int:
    preds = []
    for compound_id, row in _unique_rows(args.predictions, args.id_col):
        prediction = {"compound_id": compound_id, "y_pred": float(row[args.pred_col])}
        for column in ("y_lo", "y_hi"):
            if row.get(column) not in (None, ""):
                prediction[column] = float(row[column])
        preds.append(prediction)
    commitment = commit_predictions(
        manifest_path=args.manifest,
        predictions=preds,
        commitment_path=args.out,
        model_name=args.model_name,
    )
    print(
        json.dumps(
            {
                "status": "committed",
                "vault_id": commitment.vault_id,
                "model_name": commitment.model_name,
                "n_predictions": commitment.n_predictions,
                "predictions_sha256": commitment.predictions_sha256,
            },
            indent=2,
        )
    )
    return 0


def _cmd_unseal(args: argparse.Namespace) -> int:
    report = verify_and_unseal(
        manifest_path=args.manifest,
        key_path=args.key,
        commitment_path=args.commitment,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.to_json() + "\n", encoding="utf-8")
    print(report.to_json())
    return 0


def _cmd_check_contracts(args: argparse.Namespace) -> int:
    registry = {
        "ridge": LocalTanimotoRidge(),
        "kriging": MinMaxTanimotoKriging(),
        "rf": RandomForestSAR(),
    }
    if args.model == "verified":
        selected = ["ridge", "kriging"]
    elif args.model == "all":
        selected = list(registry.keys())
    else:
        selected = [args.model]
    results: dict[str, Any] = {}
    all_passed = True

    for name in selected:
        rep = verify_model_contracts(registry[name], strict=False)
        results[name] = rep.to_dict()
        if not rep.passed:
            all_passed = False

    print(json.dumps({"passed": all_passed, "models": results}, indent=2, allow_nan=False))
    return 0 if all_passed else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sar-guard",
        description="Leakage-proof SAR evaluation firewall, 128-bit salted SHA-256 blind vault, and mathematical property contracts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit-split", help="Audit train/test SMILES split across 3 firewall gates.")
    p_audit.add_argument("--train", required=True, help="Path to train CSV/JSON.")
    p_audit.add_argument("--test", required=True, help="Path to test CSV/JSON.")
    p_audit.add_argument("--smiles-col", default="smiles", help="Column/key name for SMILES.")
    p_audit.add_argument("--tanimoto-threshold", type=float, default=0.65)
    p_audit.add_argument("--scaffold-mode", choices=["atomic", "generic", "both"], default="both")
    p_audit.add_argument("--non-strict", action="store_true", help="Exit 0 even if split fails.")
    p_audit.add_argument("--out", help="Optional path to save SplitAuditReceipt JSON.")
    p_audit.set_defaults(func=_cmd_audit_split)

    p_seal = sub.add_parser("seal", help="Seal ground-truth outcomes with 128-bit salted SHA-256 hashes.")
    p_seal.add_argument("--input", required=True, help="Path to outcomes CSV/JSON.")
    p_seal.add_argument("--manifest", required=True, help="Output public BlindVaultManifest JSON.")
    p_seal.add_argument("--key", required=True, help="Output private salt/outcome key JSON.")
    p_seal.add_argument("--id-col", default="compound_id")
    p_seal.add_argument("--y-col", default="y")
    p_seal.add_argument("--smiles-col", default="smiles")
    p_seal.add_argument("--cluster-col", default="cluster_id")
    p_seal.add_argument("--benchmark-name", default="blind-sar-eval")
    p_seal.set_defaults(func=_cmd_seal)

    p_commit = sub.add_parser("commit", help="Commit model predictions against a sealed manifest.")
    p_commit.add_argument("--manifest", required=True)
    p_commit.add_argument(
        "--predictions", required=True, help="CSV/JSON with compound_id, y_pred and optional y_lo, y_hi."
    )
    p_commit.add_argument("--out", required=True, help="Output PredictionCommitment JSON.")
    p_commit.add_argument("--id-col", default="compound_id")
    p_commit.add_argument("--pred-col", default="y_pred")
    p_commit.add_argument("--model-name", default="unnamed-model")
    p_commit.set_defaults(func=_cmd_commit)

    p_unseal = sub.add_parser("unseal", help="Verify commitments and unseal blind vault outcomes.")
    p_unseal.add_argument("--manifest", required=True)
    p_unseal.add_argument("--key", required=True)
    p_unseal.add_argument("--commitment", required=True)
    p_unseal.add_argument("--out", help="Optional path to write unsealed report JSON.")
    p_unseal.set_defaults(func=_cmd_unseal)

    p_contracts = sub.add_parser("check-contracts", help="Verify mathematical invariants on reference baselines.")
    p_contracts.add_argument(
        "--model",
        choices=["verified", "ridge", "kriging", "rf", "all"],
        default="verified",
    )
    p_contracts.set_defaults(func=_cmd_check_contracts)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
