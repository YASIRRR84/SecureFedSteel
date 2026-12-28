
"""
SecureFedSteel: SteelBench Uncertainty Calibration Audit

Purpose:
- Verify saved prediction intervals
- Check PICP and MPIW consistency
- Evaluate nominal 90% prediction interval coverage
- Analyze coverage by steel family and data source
- Calculate Wilson 95% confidence intervals
- Export results to Excel and CSV

This is a post-hoc diagnostic.
No model retraining or recalibration is performed.
Test labels are not used to tune the intervals.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = Path(__file__).resolve().parent

NOMINAL_COVERAGE = 0.90

# Numerical tolerance for comparing saved MPIW values.
MPIW_RTOL = 1e-6
MPIW_ATOL = 1e-3

# Coverage is a discrete fraction, so keep its check strict.
PICP_TOL = 1e-7


# ============================================================
# 2. FIND LATEST EXPERIMENT FOLDER
# ============================================================

def newest(directory: Path, pattern="batch_*") -> Path:

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {directory}"
        )

    folders = [
        p for p in directory.glob(pattern)
        if p.is_dir()
    ]

    if not folders:
        raise FileNotFoundError(
            f"No folder matching {pattern} in {directory}"
        )

    return max(
        folders,
        key=lambda p: p.stat().st_mtime
    )


# ============================================================
# 3. WILSON CONFIDENCE INTERVAL
# ============================================================

def wilson(k, n, z=1.95996398454):

    if n == 0:
        return float("nan"), float("nan")

    p = k / n

    denominator = 1 + z**2 / n

    center = (
        p + z**2 / (2 * n)
    ) / denominator

    half_width = (
        z * math.sqrt(
            p * (1 - p) / n
            + z**2 / (4 * n**2)
        )
    ) / denominator

    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)

    return lower, upper


# ============================================================
# 4. GROUP-WISE CALIBRATION METRICS
# ============================================================

def metric_rows(frame, keys, nominal):

    output = []

    for group, part in frame.groupby(
        keys,
        dropna=False,
        sort=True
    ):

        if not isinstance(group, tuple):
            group = (group,)

        n = len(part)
        covered = int(part["Covered"].sum())

        picp = covered / n

        lower, upper = wilson(covered, n)

        record = dict(zip(keys, group))

        record.update({

            "N": n,

            "Covered": covered,

            "PICP": picp,

            "Nominal": nominal,

            "Coverage_Gap": picp - nominal,

            "Wilson95_L": lower,

            "Wilson95_U": upper,

            "MPIW": float(
                part["Width"].mean()
            ),

            "Mean_Absolute_Error": float(
                part["AbsError"].mean()
            ),

            "Small_Group": n < 20
        })

        output.append(record)

    return output


# ============================================================
# 5. MAIN CALIBRATION AUDIT
# ============================================================

def run():

    parser = argparse.ArgumentParser(
        description="SecureFedSteel Calibration Audit"
    )

    parser.add_argument(
        "--batch",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--a-batch",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--b-batch",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10
    )

    args = parser.parse_args()

    if not 0 < args.alpha < 1:
        parser.error(
            "Alpha must be between 0 and 1"
        )

    nominal = 1 - args.alpha

    print(
        "\nSECUREFEDSTEEL CALIBRATION AUDIT",
        flush=True
    )

    print("=" * 65)

    print(
        f"Nominal coverage: {nominal * 100:.1f}%"
    )

    # --------------------------------------------------------
    # 6. LOCATE PREVIOUS EXPERIMENTS
    # --------------------------------------------------------

    batch = (
        args.batch
        or newest(
            BASE / "results" / "securefedsteel_steelbench"
        )
    )

    root = BASE / "steelbench_federated"

    conf_a = (
        args.a_batch
        or newest(root, "batch_*")
    )

    conf_b = (
        args.b_batch
        or newest(
            root,
            "configuration_B_balanced_*"
        )
    )

    print("\nExperiment folder:", batch)

    print("Configuration A:", conf_a)
    print("Configuration B:", conf_b)

    final_path = batch / "final_results.csv"

    if not final_path.exists():
        raise FileNotFoundError(
            f"Missing experimental results: {final_path}"
        )

    final = pd.read_csv(final_path)

    expected_columns = {

        "Configuration",
        "Seed",
        "Attack",
        "Attack_Scale",
        "Malicious_N",
        "Method",
        "PICP",
        "MPIW"
    }

    missing_columns = (
        expected_columns - set(final.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if not args.quick and len(final) != 520:
        raise ValueError(
            f"Expected 520 scenarios, found {len(final)}"
        )

    print("\nTotal scenarios:", len(final))

    # --------------------------------------------------------
    # 7. LOAD ORIGINAL TEST DATA
    # --------------------------------------------------------

    evaluation_data = {}

    for cfg, folder in [
        ("A", conf_a),
        ("B", conf_b)
    ]:

        test_path = (
            folder / "raw_partitions" / "test.csv"
        )

        if not test_path.exists():
            raise FileNotFoundError(test_path)

        raw = pd.read_csv(test_path)

        required = [
            "tensile_strength",
            "steel_family",
            "source",
            "grade_id"
        ]

        for column in required:
            if column not in raw.columns:
                raise ValueError(
                    f"{cfg}: Missing {column}"
                )

        evaluation_data[cfg] = (
            raw.reset_index(drop=True)
        )

    if not evaluation_data["A"].equals(
        evaluation_data["B"]
    ):
        raise ValueError(
            "Configuration A and B test records differ."
        )

    print(
        "Test partition verified:",
        len(evaluation_data["A"]),
        "records"
    )

    # --------------------------------------------------------
    # 8. VERIFY SAVED PREDICTION INTERVALS
    # --------------------------------------------------------

    selected = (
        final.head(16)
        if args.quick
        else final
    )

    records = []
    scenario_results = []
    missing_files = []

    precision_warnings = []

    for index, record in enumerate(
        selected.itertuples(index=False),
        start=1
    ):

        cfg = record.Configuration

        if cfg not in evaluation_data:
            raise ValueError(
                f"Unknown configuration: {cfg}"
            )

        tag = (
            f"{cfg}_seed{record.Seed}_"
            f"{record.Attack}_"
            f"scale{record.Attack_Scale:g}_"
            f"bad{record.Malicious_N}_"
            f"{record.Method}"
        )

        interval_path = (
            batch
            / "individual_runs"
            / (tag + "_intervals.csv")
        )

        if not interval_path.exists():
            missing_files.append(str(interval_path))
            continue

        intervals = pd.read_csv(interval_path)

        required_interval_columns = [
            "Actual",
            "Predicted",
            "Lower",
            "Upper"
        ]

        if not set(
            required_interval_columns
        ).issubset(intervals.columns):

            raise ValueError(
                f"Missing interval columns in {tag}"
            )

        raw = evaluation_data[cfg]

        if len(intervals) != len(raw):
            raise ValueError(
                f"Record count mismatch: {tag}"
            )

        # Verify row order against original test labels.

        actual = pd.to_numeric(
            intervals["Actual"],
            errors="coerce"
        ).to_numpy(dtype=float)

        reference = pd.to_numeric(
            raw["tensile_strength"],
            errors="coerce"
        ).to_numpy(dtype=float)

        if not np.allclose(
            actual,
            reference,
            atol=1e-3,
            rtol=1e-6,
            equal_nan=False
        ):
            raise ValueError(
                f"Test-record alignment mismatch: {tag}"
            )

        values = intervals[
            required_interval_columns
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Nonfinite interval values: {tag}"
            )

        if (
            intervals["Upper"]
            < intervals["Lower"]
        ).any():
            raise ValueError(
                f"Negative interval width: {tag}"
            )

        # Calculate metrics directly from saved intervals.

        covered = (
            (intervals["Actual"] >= intervals["Lower"])
            &
            (intervals["Actual"] <= intervals["Upper"])
        )

        widths = (
            intervals["Upper"]
            - intervals["Lower"]
        )

        absolute_errors = np.abs(
            intervals["Actual"]
            - intervals["Predicted"]
        )

        frame = pd.DataFrame({

            "Configuration": cfg,

            "Seed": int(record.Seed),

            "Method": record.Method,

            "Attack": record.Attack,

            "Attack_Scale": float(
                record.Attack_Scale
            ),

            "Malicious_N": int(
                record.Malicious_N
            ),

            "Source": (
                raw["source"]
                .fillna("Unknown")
                .astype(str)
                .to_numpy()
            ),

            "Steel_Family": (
                raw["steel_family"]
                .fillna("Unknown")
                .astype(str)
                .to_numpy()
            ),

            "Grade_ID": (
                raw["grade_id"]
                .fillna("Unknown")
                .astype(str)
                .to_numpy()
            ),

            "Covered": covered.to_numpy(dtype=int),

            "Width": widths.to_numpy(dtype=float),

            "AbsError": absolute_errors.to_numpy(
                dtype=float
            )
        })

        picp_csv = float(frame["Covered"].mean())

        mpiw_csv = float(frame["Width"].mean())

        picp_saved = float(record.PICP)

        mpiw_saved = float(record.MPIW)

        # ----------------------------------------------------
        # 9. CORRECTED NUMERICAL CONSISTENCY CHECK
        # ----------------------------------------------------

        picp_match = (
            abs(picp_csv - picp_saved)
            <= PICP_TOL
        )

        mpiw_match = np.isclose(
            mpiw_csv,
            mpiw_saved,
            rtol=MPIW_RTOL,
            atol=MPIW_ATOL
        )

        if not picp_match or not mpiw_match:

            raise ValueError(

                f"\nINTERVAL METRIC MISMATCH: {tag}\n"

                f"PICP calculated: {picp_csv:.12f}\n"

                f"PICP stored:     {picp_saved:.12f}\n"

                f"MPIW calculated: {mpiw_csv:.12f}\n"

                f"MPIW stored:     {mpiw_saved:.12f}\n"

                "The difference exceeds numerical tolerance."
            )

        mpiw_difference = abs(
            mpiw_csv - mpiw_saved
        )

        # Record harmless numerical differences.

        if mpiw_difference > 1e-6:

            precision_warnings.append({

                "Scenario": tag,

                "MPIW_CSV": mpiw_csv,

                "MPIW_Saved": mpiw_saved,

                "Absolute_Difference": mpiw_difference
            })

        scenario_results.append({

            "Configuration": cfg,

            "Seed": int(record.Seed),

            "Attack": record.Attack,

            "Attack_Scale": float(
                record.Attack_Scale
            ),

            "Malicious_N": int(
                record.Malicious_N
            ),

            "Method": record.Method,

            "PICP": picp_csv,

            "MPIW": mpiw_csv,

            "Coverage_Gap": picp_csv - nominal
        })

        records.append(frame)

        if index % 25 == 0 or index == len(selected):

            print(
                f"Audited {index}/{len(selected)} scenarios",
                flush=True
            )

    if missing_files:

        raise FileNotFoundError(
            f"{len(missing_files)} interval files missing. "
            f"First: {missing_files[0]}"
        )

    # --------------------------------------------------------
    # 10. CONSOLIDATE RESULTS
    # --------------------------------------------------------

    data = pd.concat(
        records,
        ignore_index=True
    )

    scenario_df = pd.DataFrame(
        scenario_results
    )

    print(
        "\nAll selected prediction intervals verified."
    )

    # --------------------------------------------------------
    # 11. SOURCE-WISE CALIBRATION
    # --------------------------------------------------------

    source_keys = [

        "Configuration",
        "Seed",
        "Method",
        "Attack",
        "Attack_Scale",
        "Malicious_N",
        "Source"
    ]

    by_source = pd.DataFrame(
        metric_rows(
            data,
            source_keys,
            nominal
        )
    )

    # --------------------------------------------------------
    # 12. STEEL-FAMILY CALIBRATION
    # --------------------------------------------------------

    family_keys = [

        "Configuration",
        "Seed",
        "Method",
        "Attack",
        "Attack_Scale",
        "Malicious_N",
        "Steel_Family"
    ]

    by_family = pd.DataFrame(
        metric_rows(
            data,
            family_keys,
            nominal
        )
    )

    # --------------------------------------------------------
    # 13. MEAN AND STANDARD DEVIATION
    # --------------------------------------------------------

    group_keys = [

        "Configuration",
        "Attack",
        "Attack_Scale",
        "Malicious_N",
        "Method"
    ]

    mean_std = (
        scenario_df
        .groupby(group_keys, dropna=False)[
            ["PICP", "MPIW", "Coverage_Gap"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )

    mean_std.columns = [

        "_".join(column).rstrip("_")
        if isinstance(column, tuple)
        else column

        for column in mean_std.columns
    ]

    # --------------------------------------------------------
    # 14. SUBGROUP COVERAGE DISPARITY
    # --------------------------------------------------------

    disparities = []

    for dimension, grouped_data in [

        ("source", by_source),

        ("steel_family", by_family)

    ]:

        for group, subset in grouped_data.groupby(
            group_keys + ["Seed"],
            dropna=False
        ):

            eligible = subset[
                subset["N"] >= 20
            ]

            if len(eligible) < 2:
                continue

            disparities.append({

                **dict(
                    zip(
                        group_keys + ["Seed"],
                        group
                    )
                ),

                "Dimension": dimension,

                "Eligible_Groups": len(eligible),

                "Worst_Group_PICP": (
                    eligible["PICP"].min()
                ),

                "Best_Group_PICP": (
                    eligible["PICP"].max()
                ),

                "Coverage_Disparity": (
                    eligible["PICP"].max()
                    - eligible["PICP"].min()
                )
            })

    disparity_df = pd.DataFrame(disparities)

    precision_df = pd.DataFrame(
        precision_warnings,
        columns=[
            "Scenario",
            "MPIW_CSV",
            "MPIW_Saved",
            "Absolute_Difference"
        ]
    )

    # --------------------------------------------------------
    # 15. CREATE OUTPUT DIRECTORY
    # --------------------------------------------------------

    output_root = (
        BASE
        / "results"
        / "securefedsteel_calibration"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "batch_%Y%m%d_%H%M%S"
    )

    output_dir = output_root / timestamp

    counter = 1

    while output_dir.exists():

        output_dir = output_root / (
            f"{timestamp}_{counter}"
        )

        counter += 1

    output_dir.mkdir()

    # --------------------------------------------------------
    # 16. EXPORT CSV FILES
    # --------------------------------------------------------

    output_frames = {

        "Scenario_Coverage": scenario_df,

        "Mean_Std": mean_std,

        "By_Source": by_source,

        "By_Steel_Family": by_family,

        "Group_Disparity": disparity_df,

        "Precision_Diagnostics": precision_df
    }

    for name, frame in output_frames.items():

        filename = (
            name.lower() + ".csv"
        )

        frame.to_csv(
            output_dir / filename,
            index=False
        )

    # --------------------------------------------------------
    # 17. EXPORT EXCEL WORKBOOK
    # --------------------------------------------------------

    excel_path = (
        output_dir
        / "SecureFedSteel_Calibration_Audit.xlsx"
    )

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl"
    ) as writer:

        for sheet_name, frame in output_frames.items():

            frame.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )

    # --------------------------------------------------------
    # 18. SAVE EXPERIMENT CONFIGURATION
    # --------------------------------------------------------

    configuration = {

        "experiment": "SecureFedSteel Calibration Audit",

        "steelbench_batch": str(batch),

        "configuration_A": str(conf_a),

        "configuration_B": str(conf_b),

        "alpha": args.alpha,

        "nominal_coverage": nominal,

        "scenarios_audited": len(scenario_df),

        "MPIW_relative_tolerance": MPIW_RTOL,

        "MPIW_absolute_tolerance": MPIW_ATOL,

        "PICP_tolerance": PICP_TOL,

        "precision_differences": len(precision_df),

        "note": (
            "Diagnostic analysis only. "
            "No test-driven recalibration. "
            "Subgroup coverage is not guaranteed "
            "under distribution shift."
        )
    }

    config_path = (
        output_dir / "configuration.json"
    )

    config_path.write_text(
        json.dumps(
            configuration,
            indent=2
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 19. FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("SECUREFEDSTEEL CALIBRATION AUDIT COMPLETED")

    print("=" * 65)

    print(
        "Total scenarios audited:",
        len(scenario_df)
    )

    print(
        "Nominal coverage:",
        f"{nominal * 100:.1f}%"
    )

    print(
        "Small accepted MPIW precision differences:",
        len(precision_df)
    )

    print("\nCALIBRATION SUMMARY")

    print(
        mean_std.to_string(index=False)
    )

    print("\nRESULTS SAVED TO:")

    print(output_dir)

    print("\nEXCEL WORKBOOK:")

    print(excel_path)

    print(
        "\nCalibration analysis completed successfully."
    )


if __name__ == "__main__":
    run()
