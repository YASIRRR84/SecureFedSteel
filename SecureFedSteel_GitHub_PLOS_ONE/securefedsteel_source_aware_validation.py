"""SecureFedSteel — NEW source-aware, grade-disjoint SteelBench experiment design.

This script PREPARES DATA ONLY. It never trains models, recalibrates intervals,
modifies existing batches, or uses final test labels for parameter selection.

From your SecureFedSteel project directory on Windows:
  .\\.venv\\Scripts\\python.exe -u securefedsteel_source_aware_validation.py

Optional:
  .\\.venv\\Scripts\\python.exe -u securefedsteel_source_aware_validation.py --seed 73

Requirements: numpy, pandas, scikit-learn, openpyxl, joblib.
WARNING: This is a *new*, prospectively specified split. Its test set is NOT
an untouched historical test set; preserve the earlier CrMo_QT holdout as a
separate out-of-domain analysis. Do not compare raw test errors across splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path(r"E:\My Paper\Steel\Datasets")
TARGET = "tensile_strength"
NUMERIC = ["C", "Mn", "Cr", "Mo", "Ni", "Si", "V", "Cu", "Al", "austenitize_T", "temper_T"]
CATEGORICAL = ["quench_medium"]
PARTITIONS = ["train", "validation", "calibration", "test"]
RATIOS = {"train": 0.50, "validation": 0.15, "calibration": 0.18, "test": 0.17}


def stable_hash(value: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}|{value}".encode()).digest()[:8], "big")


def find_csv(root: Path, file_name: str) -> Path:
    if root.is_file():
        return root
    matches = sorted(p for p in root.rglob(file_name) if p.is_file())
    if not matches:
        raise FileNotFoundError(f"Cannot find {file_name} under {root}")
    if len(matches) > 1:
        print(f"Warning: multiple copies found. Using {matches[0]}", flush=True)
    return matches[0]


def clean_source(series: pd.Series) -> pd.Series:
    return series.fillna("Unknown").astype(str).str.strip().replace({"": "Unknown"})


def assign_source_groups(frame: pd.DataFrame, seed: int):
    """Assign entire grades to splits, preferentially representing each source.

    If a source has >=3 groups, reserve at least one grade for train,
    calibration and test. Validation additionally requires >=4 groups.
    For sources with only 1 or 2 groups, we explicitly report infeasibility.
    """
    # Grade is the indivisible unit. For grades spanning multiple sources,
    # choose a dominant source for the grade-level stratification only.
    groups = []
    for gid, part in frame.groupby("_group", sort=False):
        source = sorted(part["_source"].value_counts().index.astype(str))
        dominant = str(part["_source"].value_counts().index[0])
        groups.append({"group_id": gid, "source": dominant, "n": len(part),
                       "source_count": part["_source"].nunique()})
    group_df = pd.DataFrame(groups)
    group_df["partition"] = ""
    notes = []
    for source, sub in group_df.groupby("source", sort=True):
        ids = sub.index.tolist()
        ids.sort(key=lambda idx: (-int(group_df.at[idx, "n"]), stable_hash(str(group_df.at[idx, "group_id"]), seed)))
        n_groups = len(ids)
        counts = {name: 0 for name in PARTITIONS}
        row_counts = {name: 0 for name in PARTITIONS}
        total_rows = int(sub["n"].sum())
        if n_groups >= 4:
            mandatory = ["train", "calibration", "test", "validation"]
        elif n_groups == 3:
            mandatory = ["train", "calibration", "test"]
        elif n_groups == 2:
            mandatory = ["train", "test"]
        else:
            mandatory = ["train"]
        for k, slot in enumerate(mandatory):
            idx = ids[k]
            group_df.at[idx, "partition"] = slot
            counts[slot] += 1
            row_counts[slot] += int(group_df.at[idx, "n"])
        # Extra groups: assign to the partition with largest relative row deficit.
        for idx in ids[len(mandatory):]:
            candidates = ["train", "calibration", "test", "validation"]
            choice = max(candidates, key=lambda s: (
                (RATIOS[s] * total_rows - row_counts[s]) / max(1, RATIOS[s] * total_rows),
                -candidates.index(s)))
            group_df.at[idx, "partition"] = choice
            counts[choice] += 1
            row_counts[choice] += int(group_df.at[idx, "n"])
        if n_groups < 3:
            notes.append(f"Source {source!r} has only {n_groups} independent grade(s); cannot represent it in train, calibration and test without grade leakage.")
        elif n_groups == 3:
            notes.append(f"Source {source!r} has 3 grades; no validation representation while preserving train/calibration/test.")
        if (sub["source_count"] > 1).any():
            notes.append(f"Source {source!r}: some grades span multiple sources; stratification uses their dominant source, and row-level source counts may differ.")
    if (group_df["partition"] == "").any():
        raise AssertionError("Some grades were not allocated")
    mapping = dict(zip(group_df["group_id"], group_df["partition"]))
    result = frame.copy()
    result["_partition"] = result["_group"].map(mapping)
    return result, group_df, notes


def allocate_clients(train: pd.DataFrame, seed: int, k: int = 5):
    """Distribute WHOLE grades; seed largest groups separately; distribute rest by load.

    Imbalance is expected when one grade has >=159 observations; do not split it.
    """
    metadata = []
    for gid, part in train.groupby("_group", sort=False):
        metadata.append((str(gid), len(part), str(part["_source"].mode().iloc[0])))
    metadata.sort(key=lambda r: (-r[1], stable_hash(r[0], seed)))
    if len(metadata) < k:
        raise ValueError(f"Only {len(metadata)} independent training grades; need {k}")
    bins = [[] for _ in range(k)]
    sizes = [0] * k
    # The largest grade is allocated first; all subsequent grades remain intact.
    for j, (gid, n, source) in enumerate(metadata):
        idx = j if j < k else min(range(k), key=lambda c: (sizes[c], len(bins[c]), c))
        bins[idx].append(gid)
        sizes[idx] += n
    clients = [train.loc[train["_group"].isin(ids)].copy() for ids in bins]
    if any(c.empty for c in clients) or sum(len(c) for c in clients) != len(train):
        raise AssertionError("Client allocation lost records or produced an empty client")
    if sum(c["_group"].nunique() for c in clients) != train["_group"].nunique():
        raise AssertionError("A grade was divided between clients")
    return clients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--out-root", type=Path, default=BASE / "steelbench_source_aware")
    args = parser.parse_args()
    source_file = find_csv(args.data_root, "steelbench_core_open.csv")
    original = pd.read_csv(source_file)
    if TARGET not in original or "grade_id" not in original or "source" not in original:
        raise ValueError("Required columns: tensile_strength, grade_id, source")
    feature_num = [col for col in NUMERIC if col in original.columns]
    feature_cat = [col for col in CATEGORICAL if col in original.columns]
    if not feature_num:
        raise ValueError("No chemical composition features found")
    df = original.copy()
    for col in feature_num + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.loc[df[TARGET].notna()].copy().reset_index(drop=True)
    df["_source"] = clean_source(df["source"])
    df["_group"] = df["grade_id"].astype("string").str.strip()
    missing_grade = df["_group"].isna() | df["_group"].eq("").fillna(True)
    if missing_grade.any():
        raise ValueError(f"{int(missing_grade.sum())} rows have missing grade_id. Resolve identifiers before a grade-disjoint study.")
    if df["_group"].nunique() < 20:
        raise ValueError("Too few grade groups for source-aware validation")

    allocated, grade_table, notes = assign_source_groups(df, args.seed)
    splits = {s: allocated.loc[allocated["_partition"] == s].copy() for s in PARTITIONS}
    if any(p.empty for p in splits.values()):
        raise ValueError("An evaluation partition is empty; check source/grade availability")
    for a in PARTITIONS:
        for b in PARTITIONS:
            if a < b and not set(splits[a]["_group"]).isdisjoint(set(splits[b]["_group"])):
                raise AssertionError(f"Grade overlap between {a} and {b}")
    if sum(map(len, splits.values())) != len(df):
        raise AssertionError("Lost rows during split")
    clients = allocate_clients(splits["train"], args.seed)

    # Fit transformations on training rows ONLY (still a centralized prototype).
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                         ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transforms = [("num", num_pipe, feature_num)]
    if feature_cat:
        transforms.append(("cat", cat_pipe, feature_cat))
    pre = ColumnTransformer(transforms, remainder="drop", sparse_threshold=0)
    def features(part):
        x = part[feature_num + feature_cat].copy()
        for col in feature_cat:
            x[col] = x[col].fillna("MISSING").astype(str)
        return x
    pre.fit(features(splits["train"]))
    target_scaler = StandardScaler().fit(splits["train"][[TARGET]])
    cols = list(pre.get_feature_names_out())
    def encode(part):
        x = np.asarray(pre.transform(features(part)), dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite values in encoded features")
        out = pd.DataFrame(x, columns=cols)
        out[TARGET] = target_scaler.transform(part[[TARGET]]).ravel()
        out["target_original"] = part[TARGET].to_numpy()
        return out

    stamp = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    out = args.out_root / stamp
    if out.exists():
        i = 1
        while (args.out_root / f"{stamp}_{i}").exists():
            i += 1
        out = args.out_root / f"{stamp}_{i}"
    raw_dir = out / "raw_partitions"
    model_dir = out / "model_ready"
    raw_dir.mkdir(parents=True)
    model_dir.mkdir()
    for name, part in {**splits, **{f"client_{i}": c for i, c in enumerate(clients, 1)}}.items():
        part.drop(columns=["_source", "_group", "_partition"], errors="ignore").to_csv(raw_dir / f"{name}.csv", index=False)
        encode(part).to_csv(model_dir / f"{name}.csv", index=False)
    joblib.dump({"features": pre, "target": target_scaler}, out / "train_only_preprocessors.joblib")

    split_summary = pd.DataFrame([{"split": s, "rows": len(p), "grades": p["_group"].nunique(),
                                    "source_count": p["_source"].nunique(), "tensile_mean": p[TARGET].mean(),
                                    "tensile_std": p[TARGET].std()} for s, p in splits.items()])
    client_summary = pd.DataFrame([{"client": i, "rows": len(p), "grades": p["_group"].nunique(),
                                     "dominant_source": p["_source"].mode().iloc[0],
                                     "target_mean": p[TARGET].mean()} for i, p in enumerate(clients, 1)])
    source_counts = allocated.groupby(["_source", "_partition"], dropna=False).agg(
        rows=(TARGET, "size"), grades=("_group", "nunique"),
        target_mean=(TARGET, "mean"), target_std=(TARGET, "std")
    ).reset_index().rename(columns={"_source": "source", "_partition": "split"})
    family_counts = (allocated.groupby(["steel_family", "_partition"], dropna=False)
                     .agg(rows=(TARGET, "size"), grades=("_group", "nunique"))
                     .reset_index().rename(columns={"_partition": "split"})) if "steel_family" in allocated.columns else pd.DataFrame()
    cal_source = source_counts.loc[source_counts["split"] == "calibration", ["source", "rows", "grades"]].rename(columns={"rows": "calibration_rows", "grades": "calibration_grades"})
    src_adequacy = pd.DataFrame({"source": sorted(allocated["_source"].unique())}).merge(cal_source, how="left", on="source").fillna(0)
    src_adequacy["minimum_recommended_records"] = 20
    src_adequacy["condition"] = np.where(src_adequacy["calibration_rows"] >= 20, "CHECK_EXCHANGEABILITY", "INSUFFICIENT_FOR_GROUP_CALIBRATION")
    leakage_checks = pd.DataFrame([{"check": "Grade overlap between splits", "status": "PASS"},
                                   {"check": "All records accounted for", "status": "PASS"},
                                   {"check": "Client grade integrity", "status": "PASS"},
                                   {"check": "Preprocessing fit on training only", "status": "PASS"},
                                   {"check": "Untouched historical holdout", "status": "NOT_APPLICABLE_NEW_SPLIT"}])
    warnings = notes + ["This is a NEW source-aware split; previously used test labels must not be used for method selection on this new test partition.",
                        "Any source-conditional conformal guarantee requires suitable exchangeability assumptions, not simply 20+ calibration records.",
                        "Source-stratification uses known source labels; the output is not a demonstration of independent plant federation.",
                        "The original CrMo_QT holdout must be reported separately, without altering prior experiment files.",
                        "SteelBench includes NIMS-derived records; it is not automatically an independent external benchmark relative to NIMS Fatigue."]
    warnings_df = pd.DataFrame({"warning_or_limitation": warnings})
    grade_audit = grade_table.rename(columns={"group_id": "grade_id"})
    with pd.ExcelWriter(out / "SecureFedSteel_Source_Aware_Audit.xlsx", engine="openpyxl") as writer:
        for name, frame in {"Split_Summary": split_summary, "Client_Summary": client_summary,
                            "Source_Counts": source_counts, "Family_Counts": family_counts,
                            "Calibration_Adequacy": src_adequacy, "Grade_Assignments": grade_audit,
                            "Integrity_Checks": leakage_checks, "Warnings": warnings_df}.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    config = {"data_file": str(source_file), "seed": args.seed, "split_ratios_requested": RATIOS,
              "split_ratios_observed": {s: len(p) / len(df) for s, p in splits.items()},
              "group_key": "grade_id", "features": cols, "target": TARGET,
              "preprocessing": "Pooled training-only, NOT private federated statistics",
              "protocol": "New source-aware split (not historical untouched test)",
              "warnings": warnings}
    (out / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nSECUREFEDSTEEL SOURCE-AWARE PARTITION PREPARATION")
    print("=" * 60)
    print("Input:", source_file)
    print("Records:", len(df), "Unique grades:", df["_group"].nunique())
    print("\nSPLIT SUMMARY:\n", split_summary.to_string(index=False))
    print("\nCLIENT SUMMARY:\n", client_summary.to_string(index=False))
    print("\nSOURCE-BASED CALIBRATION AVAILABILITY:\n", src_adequacy.to_string(index=False))
    for line in warnings:
        print("WARNING:", line)
    print("\nSaved:", out / "SecureFedSteel_Source_Aware_Audit.xlsx")
    print("No existing datasets or experiment batches were modified.")


if __name__ == "__main__":
    main()
