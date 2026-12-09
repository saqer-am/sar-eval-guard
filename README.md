# `sar-eval-guard`

**Leakage-proof SAR evaluation firewall, 128-bit salted SHA-256 blind pre-registration vault, black-box mathematical property contracts, and scientific bootstrap/conformal auditing.**

[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20contracts-10b981)](#testing--ci)
[![Python](https://img.shields.io/badge/python-3.10%2B-38bdf8)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](./LICENSE)

Machine learning structure-activity relationship (SAR) benchmarks routinely fail in real medicinal chemistry campaigns due to four silent evaluation bugs: stereoisomer/tautomer memorization, shared Murcko ring-graph leakage, transductive query-pool normalization, and post-hoc threshold or subset cherry-picking. `sar-eval-guard` enforces hard chemical, cryptographic, mathematical, and statistical gates before any number reaches a leaderboard.

## Architecture

```mermaid
flowchart LR
    A[Train / Test SMILES] --> B[ChemicalSplitFirewall]
    B -->|Gate 1: Zero InChIKey-14| B1[Blocks Stereoisomers, Tautomers, Salts]
    B -->|Gate 2: Zero Murcko Scaffolds| B2[Blocks Atomic & Generic Ring Graphs]
    B -->|Gate 3: Tanimoto < 0.65| B3[Blocks Close Morgan Neighbors]
    B --> R1[SHA-256 SplitAuditReceipt]

    C[True Assay Outcomes] --> D[128-bit Salted SHA-256 Blind Vault]
    D --> M[Public BlindVaultManifest]
    M --> P[commit_predictions]
    P --> U[verify_and_unseal]

    F[Model predict_fn] --> K[4 Mathematical Contracts]
    K --> K1[Cheng-Prusoff Shift Equivariance]
    K --> K2[Support Permutation Invariance]
    K --> K3[Query Decoy Independence]
    K --> K4[IEEE Float64 Reproducibility]

    U --> S[Metrics & Audits]
    S --> S1[cRMSE / MAE kcal/mol & DMTA W2F@B]
    S --> S2[10,000x Paired Cluster Bootstrap]
    S --> S3[Mondrian 80%/90% & 0-Crossing Audit]
```

## Key Modules

1. **`ChemicalSplitFirewall`** ([`src/sar_eval_guard/firewall.py`](./src/sar_eval_guard/firewall.py))
   - **Gate 1 (`InChIKey-14`):** Zero shared 14-character connectivity cores (desalted largest fragment), blocking stereoisomers, tautomers, and salt forms.
   - **Gate 2 (Bemis-Murcko Scaffolds):** Zero shared atomic scaffolds and/or generic carbon/single-bond ring frameworks.
   - **Gate 3 (Morgan Tanimoto):** Strictly enforces `max_cross_tanimoto < 0.65` (configurable) using 2048-bit radius-2 Morgan fingerprints and emits a SHA-256-signed `SplitAuditReceipt`.
2. **128-Bit Salted SHA-256 Blind Vault** ([`src/sar_eval_guard/blind_vault.py`](./src/sar_eval_guard/blind_vault.py))
   - `seal_outcomes()` generates per-compound 128-bit CSPRNG hex salts and publishes `SHA256(f"{compound_id}|{salt}|{y:.6f}")` in `BlindVaultManifest` (stripping true outcomes and salts).
   - `commit_predictions()` locks complete timestamped prediction vectors prior to unsealing, rejecting partial/cherry-picked subsets.
   - `verify_and_unseal()` verifies every hash with constant-time digest comparison before scoring.
3. **Model-Agnostic Mathematical Property Contracts** ([`src/sar_eval_guard/contracts.py`](./src/sar_eval_guard/contracts.py))
   - `assert_cheng_prusoff_shift_equivariance(..., delta=1.37, atol=1e-6)`
   - `assert_support_permutation_invariance(..., atol=1e-12)`
   - `assert_query_decoy_independence(..., atol=1e-12)`
   - `assert_float64_reproducibility(..., atol=1e-15)`
4. **Scientific Metrics, Bootstrap & Conformal Audits** ([`src/sar_eval_guard/metrics.py`](./src/sar_eval_guard/metrics.py))
   - `LN10_RT_298K = 1.3636` `pIC50 -> kcal/mol` conversion, `crmse_kcal()`, `mae_kcal()`, `target_weighted_r()`, `top_k_hit_rate()`, `top_1_regret()`, `winner_to_front_at_budget()` (`W2F@B`).
   - `paired_cluster_bootstrap(n_resamples=10000)` with 95% CIs and two-sided p-values.
   - `mondrian_coverage_audit()` verifying empirical `80%/90%` coverage and exact `0` intra-level or nested quantile crossings.
5. **IEEE `float64` Reference Baselines & `sar-guard` CLI** ([`src/sar_eval_guard/baselines.py`](./src/sar_eval_guard/baselines.py), [`src/sar_eval_guard/cli.py`](./src/sar_eval_guard/cli.py))
   - `LocalTanimotoRidge` and `MinMaxTanimotoKriging` pass every mathematical contract in `contracts.py`; `RandomForestSAR` is included as a standard ML baseline.

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

### Python API

```python
from sar_eval_guard import (
    ChemicalSplitFirewall,
    LocalTanimotoRidge,
    verify_model_contracts,
)

fw = ChemicalSplitFirewall(tanimoto_threshold=0.65, scaffold_mode="both")
receipt = fw.audit(
    train_smiles=["c1ccncc1", "CC(=O)Oc1ccccc1C(=O)O"],
    test_smiles=["C1CCC1", "O=C1CCC(=O)N1"],
)
assert receipt.passed and receipt.verify_signature()

model = LocalTanimotoRidge(alpha=1.0)
report = verify_model_contracts(model, strict=True)
assert report.passed
```

### `sar-guard` CLI

```bash
sar-guard audit-split --train train.csv --test test.csv --out receipt.json
sar-guard seal --input outcomes.csv --manifest manifest.json --key vault.vault-key.json
sar-guard commit --manifest manifest.json --predictions preds.csv --out commitment.json
sar-guard unseal --manifest manifest.json --key vault.vault-key.json --commitment commitment.json
sar-guard check-contracts --model verified
```

## Testing & CI

```bash
pytest -q
```

Docker verification:

```bash
docker build -t sar-eval-guard .
docker run --rm sar-eval-guard
```
