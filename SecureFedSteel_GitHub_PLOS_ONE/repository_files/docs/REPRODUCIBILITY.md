# Pre-release reproduction instructions

Recover the exact historical inputs rather than creating replacement datasets:
- data/NIMS Fatigue.csv and data/steelbench_core_open.csv.
- federated_data/client_1.csv through client_5.csv, global_test.csv, client_summary.csv.
- steelbench_federated/batch_20261121_125934 (A).
- steelbench_federated/configuration_B_balanced_20261121_130529 (B).
- steelbench_source_aware/batch_20261203_124908 (exploratory).
- Each SteelBench batch: configuration.json, raw_partitions/ and model_ready/ with train, validation, calibration, test and client_1 through client_5 CSVs; original audit workbooks.
- Record-level CSVs from the original result batches' individual_runs folders.

| Protocol | Train | Validation | Calibration | Test |
|---|---:|---:|---:|---:|
| NIMS grouped | 288 | — | — | 72 |
| NIMS uncertainty-aware | 204 | 39 | 45 | 72 |
| SteelBench A/B | 690 | 267 | 133 | 270 |
| SteelBench exploratory | 657 | 154 | 298 | 251 |

A/B use identical evaluation partitions. Do not combine exploratory and historical holdouts. Verify grade disjointness, composition disjointness, identical A/B evaluation and original data provenance. NIMS overlap with SteelBench is a limitation.

Record original Python, MATLAB, hardware, package versions and OS. The requirements.txt list has not been tested in a clean environment. Inspect hard-coded paths and command-line arguments. Keep historic outputs intact. Suggested replay commands from the project folder (not completed runs):

```sh
python securefedsteel_steelbench.py --a-batch steelbench_federated/batch_20261121_125934 --b-batch steelbench_federated/configuration_B_balanced_20261121_130529 --seeds 11 21 42 52 62 --out-dir reproduction_runs/steelbench
python securefedsteel_calibration_optimization.py --original-batch results/securefedsteel_steelbench/batch_20261121_142414 --a-batch steelbench_federated/batch_20261121_125934 --b-batch steelbench_federated/configuration_B_balanced_20261121_130529 --seeds 11 21 42 52 62 --out-dir reproduction_runs/calibration
python securefedsteel_source_aware_training_verified.py --batch steelbench_source_aware/batch_20261203_124908 --seeds 11 21 42 52 62 --out-root reproduction_runs/source_aware
```

Confirm which original/fixed/verified script produced the historical source-aware batch before claiming exact replay. Compare per-seed metrics, interval values and manuscript figures/tables. For NIMS use original preprocessing and baseline scripts. Reproduce figures 3–13 with MATLAB; Figure 3 embeds RF reference values, which require original output verification. Do not claim full reproducibility until the checks pass.
