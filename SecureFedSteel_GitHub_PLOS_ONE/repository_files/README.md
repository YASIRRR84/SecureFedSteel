# SecureFedSteel

Python experiment scripts, MATLAB plotting scripts and saved numerical results for the manuscript. See RESULTS_INDEX.tsv for the saved batch behind each figure and Table 6.

## Plot from saved outputs

Open the extracted repository root in MATLAB and run addpath(fullfile(pwd,'figures')). Call a function by the filename without .m. For Figure 6 use Figure_6_NIMS_Ablation_Line. If Figure 3 prompts for a workbook, select results/automated_poisoning/batch_20261120_130101/SecureFedSteel_Results.xlsx. Figure 3 embeds the centralized RF reference values.

## Training

Use Python 3.11 and install the recorded dependencies with python -m pip install -r requirements.txt. Consult the scripts and saved configuration JSON for input paths and settings. The Python scripts retain the original input configuration and may require local path changes. Keep the original SteelBench A/B holdout separate from the exploratory source-aware split. The archive was checked for integrity and the Python files for syntax. Full retraining and clean-environment MATLAB reproduction were not run during packaging.

## Data and release

The manuscript references the upstream datasets. Exact working extracts (360 NIMS records and 1,360 SteelBench records), prepared partitions, and record-level interval outputs are not in this archive. Confirm redistribution permissions and deposit the exact study inputs and other underlying data or document how to reconstruct them. Add the author-approved open-source code license, public repository link and archival DOI before release. The author manuscript PDF is a separate submission file.

Local scripts excluded for syntax errors:
- poisoning_experiment.py line 16: invalid syntax

## Additional release documentation

See [data/README.md](data/README.md), [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), and [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md). The source data and record-level outputs remain pending. Citation metadata is provisional. The code licence and archival DOI have not been finalized.
