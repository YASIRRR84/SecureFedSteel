"""SecureFedSteel: SteelBench source-shift and dataset-integrity audit.

Run from C:\\Users\\Yasyr\\SecureFedSteel in PowerShell:
    .\\.venv\\Scripts\\python.exe -u securefedsteel_source_shift_audit.py

Optional explicit paths:
    .\\.venv\\Scripts\\python.exe -u securefedsteel_source_shift_audit.py --a-batch "..." --b-batch "..."

This program does not retrain, calibrate, modify or delete original datasets.
It checks actual raw partition CSV files; it does NOT use final-test labels to
select a model, correct a split, or tune calibration thresholds.
Requires pandas, numpy, scipy, openpyxl, matplotlib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "calibration", "test")
DIMS = ("source", "steel_family", "data_tier")
NUM_COLS = ("C", "Mn", "Cr", "Mo", "Ni", "Si", "V", "Cu", "Al", "austenitize_T", "temper_T")
TARGET = "tensile_strength"
MISSING = "<MISSING>"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a-batch", type=Path, default=None)
    p.add_argument("--b-batch", type=Path, default=None)
    p.add_argument("--nims-csv", type=Path, default=None,
                   help="Optional exact NIMS Fatigue.csv path; otherwise search E: drive dataset directory")
    p.add_argument("--out-dir", type=Path, default=BASE / "results" / "securefedsteel_source_shift_audit")
    p.add_argument("--min-cal-group", type=int, default=20,
                   help="Minimum calibration records to flag a group as sample-size sufficient (not a coverage guarantee)")
    p.add_argument("--quick", action="store_true", help="Full integrity checks; shorter console tables")
    a = p.parse_args()
    if a.min_cal_group < 1:
        p.error("--min-cal-group must be >= 1")
    return a


def latest(root: Path, pattern: str) -> Path:
    choices = [p for p in root.glob(pattern) if p.is_dir()]
    if not choices:
        raise FileNotFoundError(f"Cannot find {pattern} under {root}; supply --a-batch / --b-batch")
    return max(choices, key=lambda p: p.stat().st_mtime)


def canonical_scalar(x):
    if pd.isna(x) or str(x).strip() == "":
        return MISSING
    return str(x).strip()


def distinct_ids(df, key):
    # Missing identifiers must never be silently regarded as one real grade.
    if key not in df:
        raise ValueError(f"Required grouping field '{key}' is absent")
    s = df[key].map(canonical_scalar)
    if s.eq(MISSING).any():
        raise ValueError(f"Missing {key} in partition; cannot verify group-disjoint split")
    return set(s)


def row_fingerprints(df):
    """A row multiset fingerprint, preserving duplicates and independent of row order."""
    col_order = sorted(df.columns.tolist())
    normalized = df[col_order].fillna(MISSING).astype(str)
    hashes = pd.util.hash_pandas_object(normalized, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(np.sort(hashes).tobytes()).hexdigest()


def load_partition_dir(folder):
    path = folder / "raw_partitions"
    if not path.is_dir():
        raise FileNotFoundError(f"Missing raw partition directory: {path}")
    d = {}
    for name in SPLITS:
        file = path / (name + ".csv")
        if not file.is_file():
            raise FileNotFoundError(f"Missing raw partition: {file}")
        d[name] = pd.read_csv(file, low_memory=False)
    clients = {}
    for i in range(1, 6):
        file = path / f"client_{i}.csv"
        if not file.is_file():
            raise FileNotFoundError(f"Missing client: {file}")
        clients[i] = pd.read_csv(file, low_memory=False)
    cfg_file = folder / "configuration.json"
    config = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    return d, clients, config


def safe_data_counts(partitions, cfg):
    rows = []
    for split, df in partitions.items():
        rec = {"Configuration": cfg, "Split": split, "Records": len(df)}
        for col in ("grade_id", "heat_id", "source", "steel_family"):
            rec[f"Unique_{col}"] = (df[col].nunique(dropna=True) if col in df else np.nan)
        y = pd.to_numeric(df[TARGET], errors="coerce") if TARGET in df else pd.Series(dtype=float)
        rec.update({"Target_N": int(y.notna().sum()), "Target_Mean": float(y.mean()),
                    "Target_SD": float(y.std(ddof=1)), "Target_Median": float(y.median()),
                    "Target_P10": float(y.quantile(.10)), "Target_P90": float(y.quantile(.90))})
        rows.append(rec)
    return rows


def audit_internal_splits(partitions, clients, cfg, grade_key):
    records = []
    grade_sets = {k: distinct_ids(df, grade_key) for k, df in partitions.items()}
    for i, x in enumerate(SPLITS):
        for y in SPLITS[i + 1:]:
            overlap = grade_sets[x].intersection(grade_sets[y])
            records.append({"Configuration": cfg, "Check": "Partition grade overlap", "Left": x,
                            "Right": y, "Overlap": len(overlap), "Status": "PASS" if not overlap else "FAIL",
                            "Example_IDs": "; ".join(sorted(overlap)[:5])})
    train = partitions["train"]
    client_grade_sets = {}
    for cid, df in clients.items():
        client_grade_sets[cid] = distinct_ids(df, grade_key)
        records.append({"Configuration": cfg, "Check": "Client nonempty", "Left": f"client_{cid}",
                        "Right": "", "Overlap": 0, "Status": "PASS" if len(df) else "FAIL", "Example_IDs": ""})
    for cid in clients:
        for other in clients:
            if cid < other:
                overlap = client_grade_sets[cid] & client_grade_sets[other]
                records.append({"Configuration": cfg, "Check": "Client grade overlap",
                                "Left": f"client_{cid}", "Right": f"client_{other}",
                                "Overlap": len(overlap), "Status": "PASS" if not overlap else "FAIL",
                                "Example_IDs": "; ".join(sorted(overlap)[:5])})
    union = set().union(*client_grade_sets.values())
    records.append({"Configuration": cfg, "Check": "All training grades allocated once",
                    "Left": "all clients", "Right": "train", "Overlap": len(union ^ grade_sets["train"]),
                    "Status": "PASS" if union == grade_sets["train"] else "FAIL",
                    "Example_IDs": "; ".join(sorted(union ^ grade_sets["train"])[:5])})
    # Compare all training raw rows by normalized multiset, to detect accidental loss or replication.
    train_cols = sorted(set(train.columns))
    concatenated = pd.concat([clients[i].reindex(columns=train_cols) for i in clients], ignore_index=True)
    all_rows_equal = row_fingerprints(train) == row_fingerprints(concatenated)
    records.append({"Configuration": cfg, "Check": "Client rows exactly reconstruct training multiset",
                    "Left": "all clients", "Right": "train", "Overlap": 0,
                    "Status": "PASS" if all_rows_equal else "FAIL", "Example_IDs": ""})
    return records


def client_summary(clients, cfg, grade_key):
    rows = []
    for cid, df in clients.items():
        source = df["source"].map(canonical_scalar) if "source" in df else pd.Series([MISSING] * len(df))
        y = pd.to_numeric(df[TARGET], errors="coerce")
        row = {"Configuration": cfg, "Client": cid, "Records": len(df),
               "Grades": len(distinct_ids(df, grade_key)), "Sources": int(source.nunique()),
               "Dominant_Source": source.mode().iloc[0] if len(source) else MISSING,
               "Target_Mean": y.mean(), "Target_SD": y.std(ddof=1)}
        if "C" in df:
            carbon = pd.to_numeric(df["C"], errors="coerce")
            row["Carbon_Min"] = carbon.min()
            row["Carbon_Max"] = carbon.max()
        rows.append(row)
    return rows


def category_table(partitions, cfg, col, include_clients=None):
    if col not in next(iter(partitions.values())):
        return []
    records = []
    categories = sorted(set().union(*[
        set(frame[col].map(canonical_scalar)) for frame in partitions.values()
    ]))
    for val in categories:
        counts = {split: int(frame[col].map(canonical_scalar).eq(val).sum())
                  for split, frame in partitions.items()}
        n = sum(counts.values())
        row = {"Configuration": cfg, "Dimension": col, "Group": val,
               "Total": n, **{f"{k}_N": v for k, v in counts.items()}}
        for split in SPLITS:
            row[f"{split}_Pct"] = 100 * counts[split] / max(1, len(partitions[split]))
        row["Calibration_Share_Within_Group"] = counts["calibration"] / n if n else np.nan
        records.append(row)
    return records


def adequacy_table(partitions, cfg, min_count):
    rows = []
    for col in ("source", "steel_family"):
        if col not in partitions["calibration"] or col not in partitions["test"]:
            continue
        all_groups = sorted(set(partitions["calibration"][col].map(canonical_scalar)) |
                            set(partitions["test"][col].map(canonical_scalar)))
        for group in all_groups:
            n_cal = int(partitions["calibration"][col].map(canonical_scalar).eq(group).sum())
            n_test = int(partitions["test"][col].map(canonical_scalar).eq(group).sum())
            # At alpha=.1, >=9 examples needed for a finite basic split-conformal order statistic.
            rows.append({"Configuration": cfg, "Dimension": col, "Group": group,
                         "Calibration_N": n_cal, "Test_N": n_test,
                         "Calibration_Min20": n_cal >= min_count,
                         "Finite_90pct_Quantile_Possible": n_cal >= 9,
                         "Test_Without_Calibration": bool(n_test and not n_cal),
                         "Comment": ("NO CALIBRATION EXAMPLES" if n_test and not n_cal
                                     else "Sparse calibration" if n_cal < min_count else "Sample-size threshold met")})
    return rows


def feature_missingness(parts, cfg):
    rows = []
    cols = [x for x in (*NUM_COLS, "quench_medium", "condition") if x in parts["train"].columns]
    for col in cols:
        for split, df in parts.items():
            values = df[col]
            missing = values.isna() | values.astype("string").str.strip().eq("").fillna(False)
            rows.append({"Configuration": cfg, "Column": col, "Split": split,
                         "Records": len(df), "Missing_N": int(missing.sum()),
                         "Missing_Percent": 100 * float(missing.mean())})
        for dimension in ("source", "steel_family"):
            if dimension not in parts["train"]:
                continue
            for split in ("train", "calibration", "test"):
                df = parts[split]
                for group, sub in df.groupby(df[dimension].map(canonical_scalar), dropna=False):
                    miss = sub[col].isna() | sub[col].astype("string").str.strip().eq("").fillna(False)
                    rows.append({"Configuration": cfg, "Column": col, "Split": f"{split} by {dimension}",
                                 "Group": group, "Records": len(sub), "Missing_N": int(miss.sum()),
                                 "Missing_Percent": 100 * float(miss.mean())})
    return rows


def distribution_shift(parts, cfg):
    """Descriptive source/grade-shift diagnostics only; no test-based optimization."""
    rows = []
    for col in [*NUM_COLS, TARGET]:
        if col not in parts["train"]:
            continue
        train = pd.to_numeric(parts["train"][col], errors="coerce").dropna()
        if not len(train):
            continue
        train_mean = train.mean()
        train_sd = train.std(ddof=1)
        for split in ("validation", "calibration", "test"):
            values = pd.to_numeric(parts[split][col], errors="coerce").dropna()
            if not len(values):
                rows.append({"Configuration": cfg, "Variable": col, "Compared_Split": split,
                             "Train_N": len(train), "Split_N": 0, "Standardized_Mean_Difference": np.nan})
                continue
            spread = float(np.sqrt((train.var(ddof=1) + values.var(ddof=1)) / 2))
            smd = float((values.mean() - train_mean) / spread) if spread > 1e-12 else (0.0 if values.mean()==train_mean else np.nan)
            row = {"Configuration": cfg, "Variable": col, "Compared_Split": split,
                   "Train_N": len(train), "Split_N": len(values),
                   "Train_Mean": float(train_mean), "Split_Mean": float(values.mean()),
                   "Train_SD": float(train_sd), "Split_SD": float(values.std(ddof=1)),
                   "Standardized_Mean_Difference": smd,
                   "Abs_SMD": abs(smd) if np.isfinite(smd) else np.nan}
            rows.append(row)
    return rows


def source_target_table(parts, cfg):
    rows = []
    for split, df in parts.items():
        for dim in ("source", "steel_family"):
            if dim not in df or TARGET not in df:
                continue
            groups = df[dim].map(canonical_scalar)
            y = pd.to_numeric(df[TARGET], errors="coerce")
            temp = pd.DataFrame({"g": groups, "y": y})
            for grp, sub in temp.groupby("g"):
                rows.append({"Configuration": cfg, "Split": split, "Dimension": dim,
                             "Group": grp, "Records": len(sub), "Target_Available": int(sub.y.notna().sum()),
                             "Target_Mean": sub.y.mean(), "Target_SD": sub.y.std(ddof=1),
                             "Target_Median": sub.y.median(), "Target_P10": sub.y.quantile(.1),
                             "Target_P90": sub.y.quantile(.9)})
    return rows


def normalize_compositions(df, cols):
    # Exact composition match with rounding to 4 decimal places. This is only a
    # candidate overlap indicator; it does NOT identify identical specimens.
    x = df[list(cols)].apply(pd.to_numeric, errors="coerce")
    valid = x.notna().all(axis=1)
    x = x.loc[valid].round(4)
    key = x.astype(str).agg("|".join, axis=1)
    return set(key), int(valid.sum())


def nims_comparison(parts, optional_path, cfg):
    if not optional_path or not optional_path.exists():
        return [{"Configuration": cfg, "Audit": "External NIMS dataset", "Status": "NOT AVAILABLE",
                 "Comment": "No NIMS Fatigue.csv supplied/found. Cannot verify cross-dataset overlap."}]
    nims = pd.read_csv(optional_path, low_memory=False)
    keys = tuple(c for c in ("C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo")
                 if c in nims.columns and c in parts["train"].columns)
    if len(keys) < 5:
        return [{"Configuration": cfg, "Audit": "External NIMS dataset", "Status": "INSUFFICIENT COMMON COLUMNS",
                 "Comment": f"Only {len(keys)} common chemistry fields"}]
    old_keys, n_old = normalize_compositions(nims, keys)
    rows = []
    for split, df in parts.items():
        new_keys, n_new = normalize_compositions(df, keys)
        hits = new_keys & old_keys
        rows.append({"Configuration": cfg, "Audit": "NIMS composition-key overlap",
                     "Status": "CANDIDATE MATCHES" if hits else "NONE FOUND",
                     "Split": split, "Common_Elements": ", ".join(keys),
                     "NIMS_Valid_Rows": n_old, "SteelBench_Valid_Rows": n_new,
                     "Unique_Shared_Compositions": len(hits),
                     "Comment": "Rounded chemistry overlap is not proof of same material observation; verify source and target provenance"})
    return rows


def make_outputs(out, tables, metadata):
    out.mkdir(parents=True, exist_ok=False)
    for name, df in tables.items():
        df.to_csv(out / f"{name.lower()}.csv", index=False)
    workbook = out / "SecureFedSteel_Source_Shift_Audit.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as w:
        for name, df in tables.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
        # Readability improvements without altering values.
        for name in tables:
            ws = w.sheets[name[:31]]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                from copy import copy
                bold_font = copy(cell.font)
                bold_font.bold = True
                cell.font = bold_font
            for col in ws.columns:
                colname = col[0].column_letter
                longest = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:250])
                ws.column_dimensions[colname].width = min(max(longest + 2, 13), 55)
    (out / "configuration.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return workbook


def main():
    a = arguments()
    root = BASE / "steelbench_federated"
    paths = {"A": a.a_batch or latest(root, "batch_*"),
             "B": a.b_batch or latest(root, "configuration_B_balanced_*")}
    loaded = {}
    for cfg, path in paths.items():
        partitions, clients, config = load_partition_dir(path)
        group_key = config.get("group_key", "grade_id")
        if group_key not in partitions["train"]:
            group_key = "grade_id"  # Configuration B inherits original grouping key.
        loaded[cfg] = (partitions, clients, config, group_key)
    print("\nSECUREFEDSTEEL SOURCE SHIFT AND INTEGRITY AUDIT")
    print("=" * 67)
    for cfg, p in paths.items():
        print(f"Configuration {cfg}: {p}")

    integrity = []
    split_summary = []
    clients_summary = []
    categorical = []
    adequacy = []
    missingness = []
    shifts = []
    targets = []
    overlaps = []
    cross_config = []

    # Verify evaluation partitions are EXACTLY the same between A and B.
    pa, _, _, _ = loaded["A"]
    pb, _, _, _ = loaded["B"]
    for split in SPLITS:
        is_same = row_fingerprints(pa[split]) == row_fingerprints(pb[split])
        cross_config.append({"Check": "A/B same split record multiset", "Split": split,
                             "Status": "PASS" if is_same else "FAIL",
                             "Rows_A": len(pa[split]), "Rows_B": len(pb[split])})

    nims_path = a.nims_csv
    if nims_path is None:
        candidates = sorted(Path(r"E:\My Paper\Steel\Datasets").rglob("NIMS Fatigue.csv"))
        nims_path = candidates[0] if candidates else None

    for cfg, (parts, cparts, config, key) in loaded.items():
        integrity += audit_internal_splits(parts, cparts, cfg, key)
        split_summary += safe_data_counts(parts, cfg)
        clients_summary += client_summary(cparts, cfg, key)
        for dim in DIMS:
            categorical += category_table(parts, cfg, dim)
        adequacy += adequacy_table(parts, cfg, a.min_cal_group)
        missingness += feature_missingness(parts, cfg)
        shifts += distribution_shift(parts, cfg)
        targets += source_target_table(parts, cfg)
        overlaps += nims_comparison(parts, nims_path, cfg)

    failed = [row for row in integrity + cross_config if row["Status"] == "FAIL"]
    if failed:
        print("\nWARNING: DATA INTEGRITY FAILURES FOUND!")
        for row in failed[:20]:
            print(row)
    tables = {
        "Integrity_Checks": pd.DataFrame(integrity),
        "CrossConfig_Checks": pd.DataFrame(cross_config),
        "Split_Summary": pd.DataFrame(split_summary),
        "Client_Summary": pd.DataFrame(clients_summary),
        "Source_Family_Counts": pd.DataFrame(categorical),
        "Calibration_Adequacy": pd.DataFrame(adequacy),
        "Feature_Missingness": pd.DataFrame(missingness),
        "Feature_Shifts": pd.DataFrame(shifts),
        "Target_Distributions": pd.DataFrame(targets),
        "NIMS_Overlap_Screen": pd.DataFrame(overlaps),
    }
    timestamp = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    output = a.out_dir / timestamp
    suffix = 2
    while output.exists():
        output = a.out_dir / f"{timestamp}_{suffix}"
        suffix += 1
    info = {"study": "SecureFedSteel SteelBench source/grade shift and integrity audit",
            "configuration_A": str(paths["A"]), "configuration_B": str(paths["B"]),
            "nims_csv": str(nims_path) if nims_path else None,
            "calibration_group_flag_threshold": a.min_cal_group,
            "failed_integrity_checks": len(failed),
            "disclaimer": "Descriptive audit only. Target data are described post-hoc, not used to select a model or recalibrate."}
    file = make_outputs(output, tables, info)
    print("\nPARTITION SUMMARY")
    print(tables["Split_Summary"][["Configuration", "Split", "Records", "Unique_grade_id", "Target_Mean"]].to_string(index=False))
    print("\nCALIBRATION ADEQUACY (test groups without calibration)")
    issues = tables["Calibration_Adequacy"]
    unrepresented = issues[issues["Test_Without_Calibration"]]
    if unrepresented.empty:
        print("None")
    else:
        print(unrepresented[["Configuration", "Dimension", "Group", "Calibration_N", "Test_N"]].to_string(index=False))
    print(f"\nIntegrity check failures: {len(failed)}")
    print(f"\nAudit workbook: {file.resolve()}")
    print("No existing model or dataset files were modified.")


if __name__ == "__main__":
    main()
