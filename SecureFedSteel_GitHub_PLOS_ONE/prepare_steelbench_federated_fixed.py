"""Prepare grade-disjoint SteelBench partitions for SecureFedSteel.

Run on Windows from the SecureFedSteel project directory:
    python prepare_steelbench_federated.py

Requires: pandas, numpy, scikit-learn, openpyxl, joblib.
This is a *simulated* five-client federation, not multi-plant data.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------- USER SETTINGS -------------------------
DATA_ROOT = Path(r"E:\My Paper\Steel\Datasets")
CSV_NAME = "steelbench_core_open.csv"
OUTPUT_ROOT = Path("steelbench_federated")
SEED = 42
NUM_CLIENTS = 5
TARGET = "tensile_strength"
NUMERIC_CANDIDATES = [
    "C", "Mn", "Cr", "Mo", "Ni", "Si", "V", "Cu", "Al",
    "austenitize_T", "temper_T",
]
CATEGORICAL_CANDIDATES = ["quench_medium"]
GROUP_CANDIDATES = ["grade_id", "heat_id"]
# Repeated splits: nominally ~15% test, ~15% calibration, ~15% validation.
TEST_FRACTION = 0.15
CAL_FRACTION_REMAINDER = 0.18
VAL_FRACTION_REMAINDER = 0.22
# ---------------------------------------------------------------


def find_input(root: Path, name: str) -> Path:
    matches = sorted(p for p in root.rglob(name) if p.is_file())
    if not matches:
        raise FileNotFoundError(f"Could not find {name!r} under {root}")
    if len(matches) > 1:
        print(f"Warning: {len(matches)} copies found; using {matches[0]}")
    return matches[0]


def split_by_group(df: pd.DataFrame, fraction: float, seed: int):
    if df["_group"].nunique() < 2:
        raise ValueError("Not enough independent material groups to split")
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    idx_a, idx_b = next(splitter.split(df, groups=df["_group"]))
    return df.iloc[idx_a].copy(), df.iloc[idx_b].copy()


def main():
    source_path = find_input(DATA_ROOT, CSV_NAME)
    run_dir = OUTPUT_ROOT / f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    raw_dir = run_dir / "raw_partitions"
    encoded_dir = run_dir / "model_ready"
    raw_dir.mkdir(parents=True, exist_ok=True)
    encoded_dir.mkdir(parents=True, exist_ok=True)

    original = pd.read_csv(source_path)
    if TARGET not in original.columns:
        raise ValueError(f"Target column {TARGET!r} not found: {list(original.columns)}")

    num_cols = [c for c in NUMERIC_CANDIDATES if c in original.columns]
    cat_cols = [c for c in CATEGORICAL_CANDIDATES if c in original.columns]
    if not num_cols:
        raise ValueError("No expected chemical/processing numerical inputs found")

    data = original.copy()
    for col in num_cols + [TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in cat_cols:
        data[col] = data[col].astype("string").str.strip().replace("", pd.NA)

    before = len(data)
    data = data.loc[data[TARGET].notna()].copy()
    removed_missing_target = before - len(data)
    if len(data) < 100:
        raise ValueError(f"Only {len(data)} rows have a valid {TARGET} target")

    group_col = next((g for g in GROUP_CANDIDATES if g in data.columns
                      and data[g].notna().sum() > 0), None)
    if group_col is None:
        raise ValueError("No grade_id/heat_id available for leakage-aware grouping")
    # Missing group IDs are unique groups, not one giant 'missing' group.
    data["_group"] = data[group_col].astype("string")
    missing_group = data["_group"].isna() | data["_group"].str.strip().eq("").fillna(True)
    data.loc[missing_group, "_group"] = [f"MISSING_GROUP_ROW_{i}" for i in data.index[missing_group]]

    train_pool, test = split_by_group(data, TEST_FRACTION, SEED)
    train_pool, calibration = split_by_group(train_pool, CAL_FRACTION_REMAINDER, SEED + 1)
    train, validation = split_by_group(train_pool, VAL_FRACTION_REMAINDER, SEED + 2)

    partitions = {"train": train, "validation": validation,
                  "calibration": calibration, "test": test}
    for left_name, left_df in partitions.items():
        for right_name, right_df in partitions.items():
            if left_name < right_name:
                assert set(left_df["_group"]).isdisjoint(set(right_df["_group"])), (
                    f"Group overlap: {left_name} / {right_name}"
                )

    # Make one simulated client from each consecutive slice of groups ordered by
    # (dominant source, median carbon composition); preserves group identity.
    # Source and carbon are used only to generate heterogeneous client partitions.
    group_info = []
    for gid, grp in train.groupby("_group", sort=False):
        sources = grp["source"].fillna("unknown").astype(str) if "source" in grp else pd.Series(["unknown"])
        dominant_source = sources.value_counts().index[0]
        carbon = float(grp["C"].median()) if "C" in grp and grp["C"].notna().any() else 0.0
        group_info.append((gid, dominant_source, carbon, len(grp)))
    group_info.sort(key=lambda row: (row[1], row[2], row[0]))
    if len(group_info) < NUM_CLIENTS:
        raise ValueError("Not enough training material groups for five clients")

    # Split by roughly equal numbers of *rows*, retaining whole groups.
    # Because sorted by source and carbon, groups will form heterogeneous clients.
    total_rows = sum(item[3] for item in group_info)
    client_group_ids = [[] for _ in range(NUM_CLIENTS)]
    client_loads = [0] * NUM_CLIENTS
    current = 0
    for idx, (gid, src, carbon, n) in enumerate(group_info):
        groups_remaining = len(group_info) - idx
        slots_remaining = NUM_CLIENTS - current - 1
        if current < NUM_CLIENTS - 1 and client_group_ids[current]:
            target_rows = total_rows / NUM_CLIENTS
            # Reserve at least one whole material group for every remaining client.
            # The earlier threshold-only rule could put all groups into fewer clients
            # when large groups kept a client's load below the target threshold.
            must_advance = groups_remaining <= slots_remaining
            reached_target = (client_loads[current] >= target_rows
                              and groups_remaining > slots_remaining)
            if must_advance or reached_target:
                current += 1
        client_group_ids[current].append(gid)
        client_loads[current] += n

    clients = [train[train["_group"].isin(ids)].copy() for ids in client_group_ids]
    assert sum(map(len, clients)) == len(train)
    assert all(len(c) > 0 for c in clients), "Empty client: review client partition algorithm"
    assert sum(c["_group"].nunique() for c in clients) == train["_group"].nunique()

    # Train-only fit: no access to validation, calibration or test statistics.
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [("numeric", numeric_pipeline, num_cols)]
    if cat_cols:
        transformers.append(("categorical", categorical_pipeline, cat_cols))
    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)

    # Use normal object columns for sklearn categorical imputation.
    def inputs(frame: pd.DataFrame) -> pd.DataFrame:
        x = frame[num_cols + cat_cols].copy()
        for col in cat_cols:
            x[col] = x[col].fillna("MISSING").astype(str)
        return x

    preprocessor.fit(inputs(train))
    target_scaler = StandardScaler().fit(train[[TARGET]])
    feature_names = list(preprocessor.get_feature_names_out())

    def write_split(name: str, frame: pd.DataFrame):
        # Raw partitions retain provenance for review; don't use group IDs as ML features.
        frame.drop(columns=["_group"]).to_csv(raw_dir / f"{name}.csv", index=False)
        features = preprocessor.transform(inputs(frame))
        array = np.asarray(features, dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values after preprocessing in {name}")
        result = pd.DataFrame(array, columns=feature_names)
        result[TARGET] = target_scaler.transform(frame[[TARGET]]).ravel()
        result["target_original"] = frame[TARGET].to_numpy()
        result.to_csv(encoded_dir / f"{name}.csv", index=False)

    for name, frame in partitions.items():
        write_split(name, frame)
    for i, frame in enumerate(clients, start=1):
        write_split(f"client_{i}", frame)

    joblib.dump({"features": preprocessor, "target": target_scaler},
                run_dir / "train_only_preprocessors.joblib")

    split_audit = pd.DataFrame([
        {"split": name, "rows": len(frame), "material_groups": frame["_group"].nunique(),
         "sources": frame["source"].nunique(dropna=True) if "source" in frame else None,
         "target_mean": frame[TARGET].mean(), "target_std": frame[TARGET].std()}
        for name, frame in partitions.items()
    ])
    client_audit = pd.DataFrame([
        {"client": i, "rows": len(frame), "material_groups": frame["_group"].nunique(),
         "dominant_source": frame["source"].fillna("unknown").astype(str).mode().iloc[0]
            if "source" in frame else "unknown",
         "carbon_min": frame["C"].min() if "C" in frame else None,
         "carbon_max": frame["C"].max() if "C" in frame else None,
         "target_mean": frame[TARGET].mean(), "target_std": frame[TARGET].std()}
        for i, frame in enumerate(clients, start=1)
    ])
    missing_audit = pd.DataFrame({"column": original.columns,
                                  "missing_count": original.isna().sum().values})
    source_audit = (data.groupby("source", dropna=False).agg(
        records=(TARGET, "size"), target_mean=(TARGET, "mean")
    ).reset_index()) if "source" in data else pd.DataFrame()
    with pd.ExcelWriter(run_dir / "SteelBench_Preparation_Audit.xlsx", engine="openpyxl") as writer:
        split_audit.to_excel(writer, sheet_name="Split_Summary", index=False)
        client_audit.to_excel(writer, sheet_name="Client_Summary", index=False)
        missing_audit.to_excel(writer, sheet_name="Missing_Values", index=False)
        source_audit.to_excel(writer, sheet_name="Sources", index=False)

    manifest = {
        "input_file": str(source_path), "input_rows": len(original),
        "rows_removed_missing_target": removed_missing_target,
        "remaining_rows": len(data), "random_seed": SEED,
        "target": TARGET, "group_key": group_col,
        "numeric_inputs": num_cols, "categorical_inputs": cat_cols,
        "n_model_features": len(feature_names), "model_feature_names": feature_names,
        "client_assignment": "whole grade groups sorted by dominant source then carbon; simulated",
        "preprocessing": "numeric median imputation + standard scaling; categorical missing token + one-hot; fitted only on fit/training partition",
        "target_scaling": "standardized using fit/training partition only",
        "privacy_note": "preprocessing uses pooled simulated train data; not a privacy-preserving implementation",
        "split_sizes": {k: len(v) for k, v in partitions.items()},
        "client_sizes": [len(x) for x in clients],
        "output_folder": str(run_dir.resolve()),
    }
    (run_dir / "configuration.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nSTEELBENCH FEDERATED DATA PREPARATION")
    print("=" * 58)
    print("Original records:", len(original))
    print("Removed (missing tensile strength):", removed_missing_target)
    print("Valid records:", len(data))
    print("Group identifier:", group_col)
    print("Model features after encoding:", len(feature_names))
    print("\nSPLITS:")
    print(split_audit.to_string(index=False))
    print("\nSIMULATED CLIENTS:")
    print(client_audit.to_string(index=False))
    print("\nSaved results:", run_dir.resolve())
    print("NEXT: Upload SteelBench_Preparation_Audit.xlsx for review")


if __name__ == "__main__":
    main()
