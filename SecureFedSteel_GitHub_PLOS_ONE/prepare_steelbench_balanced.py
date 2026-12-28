"""Create SteelBench Configuration B from an EXISTING grade-disjoint preparation.

This script never changes the original SteelBench CSV or Configuration A.
It keeps the exact same train/validation/calibration/test records and the
previously fitted training-only preprocessing. It only reallocates whole
training grade groups to five simulated clients.

Run from C:\\Users\\Yasyr\\SecureFedSteel:
    .\\.venv\\Scripts\\python.exe -u prepare_steelbench_balanced.py

Requires: pandas, numpy, joblib, openpyxl (previously installed).
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# --------- ADJUST THESE SETTINGS ONLY IF YOUR FOLDER DIFFERS ---------
A_BATCH = Path(r"C:\Users\Yasyr\SecureFedSteel\steelbench_federated\batch_20261121_125934")
NUM_CLIENTS = 5
MIN_GROUPS_PER_CLIENT = 12
SEED = 42
# ---------------------------------------------------------------


def die(message: str):
    raise RuntimeError(message)


def check_inputs(batch: Path):
    needed = [batch / "configuration.json", batch / "train_only_preprocessors.joblib"]
    for s in ("train", "validation", "calibration", "test"):
        needed += [batch / "raw_partitions" / f"{s}.csv",
                   batch / "model_ready" / f"{s}.csv"]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        die("Missing Configuration A file(s):\n" + "\n".join(missing))


def load_grade_groups(train: pd.DataFrame, key: str):
    if key not in train:
        die(f"Grade grouping field {key!r} is missing from raw train data")
    if train[key].isna().any() or train[key].astype(str).str.strip().eq("").any():
        die("Missing grade identifiers found. Please inspect original split first.")
    return train[key].astype(str)


def allocate_groups(train: pd.DataFrame, grade_key: str):
    # Largest grade is deliberately given its own client initially.  The
    # remaining grades are allocated by balancing BOTH grade counts and rows.
    # To avoid an apparent one-grade client, we first allocate a modest quota
    # of small additional grades to it, then greedily balance all remaining.
    info = train.groupby(grade_key, dropna=False, sort=False).size()
    groups = [(str(g), int(n)) for g, n in info.items()]
    if len(groups) < NUM_CLIENTS * MIN_GROUPS_PER_CLIENT:
        die(f"Only {len(groups)} material groups; cannot allocate "
            f"{MIN_GROUPS_PER_CLIENT} per client without breaking groups")

    rng = np.random.default_rng(SEED)
    rng.shuffle(groups)  # tie handling; deterministic
    groups.sort(key=lambda x: -x[1])

    allocations = [[] for _ in range(NUM_CLIENTS)]
    loads = np.zeros(NUM_CLIENTS, dtype=int)
    counts = np.zeros(NUM_CLIENTS, dtype=int)
    # Put one largest group on each client to avoid starting with empty clients.
    for cid in range(NUM_CLIENTS):
        name, n = groups.pop(0)
        allocations[cid].append(name)
        loads[cid] += n
        counts[cid] += 1

    # Ensure a minimum number of grades even for a client with a very large
    # grade. Allocate small grades first to those below quota. This is a
    # necessary trade-off: a single 159-row grade cannot be split safely.
    small_first = sorted(groups, key=lambda x: x[1])
    chosen = set()
    for cid in sorted(range(NUM_CLIENTS), key=lambda c: -loads[c]):
        while counts[cid] < MIN_GROUPS_PER_CLIENT:
            for name, n in small_first:
                if name not in chosen:
                    chosen.add(name)
                    allocations[cid].append(name)
                    loads[cid] += n
                    counts[cid] += 1
                    break
            else:
                die("Could not satisfy minimum grade count")

    remaining = [x for x in groups if x[0] not in chosen]
    remaining.sort(key=lambda x: -x[1])
    target_rows = len(train) / NUM_CLIENTS
    target_groups = len(info) / NUM_CLIENTS
    # Prefer row balance while making material-group balance a secondary goal.
    for name, n in remaining:
        def score(cid):
            prospective_rows = loads[cid] + n
            prospective_groups = counts[cid] + 1
            row_penalty = (prospective_rows / target_rows) ** 2
            group_penalty = (prospective_groups / target_groups) ** 2
            return (0.75 * row_penalty + 0.25 * group_penalty,
                    loads[cid], counts[cid], cid)
        cid = min(range(NUM_CLIENTS), key=score)
        allocations[cid].append(name)
        loads[cid] += n
        counts[cid] += 1

    return allocations, loads, counts


def main():
    check_inputs(A_BATCH)
    a_conf = json.loads((A_BATCH / "configuration.json").read_text(encoding="utf-8"))
    grade_key = a_conf.get("group_key", "grade_id")
    target = a_conf.get("target", "tensile_strength")

    raw = {}
    ready = {}
    for split in ("train", "validation", "calibration", "test"):
        raw[split] = pd.read_csv(A_BATCH / "raw_partitions" / f"{split}.csv")
        ready[split] = pd.read_csv(A_BATCH / "model_ready" / f"{split}.csv")
        if len(raw[split]) != len(ready[split]):
            die(f"Row count mismatch in Configuration A {split}")
        if target not in raw[split] or "target_original" not in ready[split]:
            die(f"Missing target fields for {split}")
        if not np.allclose(raw[split][target].to_numpy(float),
                           ready[split]["target_original"].to_numpy(float),
                           rtol=1e-7, atol=1e-6):
            die(f"Raw/model-ready rows not aligned in {split}; stopping safely")

    for x in raw.values():
        if grade_key not in x:
            die(f"Split is missing grade field {grade_key}")
    all_split_groups = {s: set(load_grade_groups(df, grade_key)) for s, df in raw.items()}
    for s1 in all_split_groups:
        for s2 in all_split_groups:
            if s1 < s2 and not all_split_groups[s1].isdisjoint(all_split_groups[s2]):
                die(f"Material group leakage detected across {s1} and {s2}")

    train = raw["train"]
    train_grade = load_grade_groups(train, grade_key)
    allocations, loads, counts = allocate_groups(train, grade_key)
    if len(set().union(*map(set, allocations))) != train_grade.nunique():
        die("Group allocation incomplete or duplicated")
    if sum(loads) != len(train):
        die("Allocation row counts do not sum to original training set")

    output = A_BATCH.parent / f"configuration_B_balanced_{datetime.now():%Y%m%d_%H%M%S}"
    out_raw = output / "raw_partitions"
    out_ready = output / "model_ready"
    out_raw.mkdir(parents=True, exist_ok=False)
    out_ready.mkdir(parents=True, exist_ok=False)

    # Reuse Configuration A's transformation. This guarantees exactly identical
    # feature columns, target scaling, and non-client datasets for fair tests.
    shutil.copy2(A_BATCH / "train_only_preprocessors.joblib", output)
    for split in raw:
        shutil.copy2(A_BATCH / "raw_partitions" / f"{split}.csv",
                     out_raw / f"{split}.csv")
        shutil.copy2(A_BATCH / "model_ready" / f"{split}.csv",
                     out_ready / f"{split}.csv")

    audits = []
    used_rows = np.zeros(len(train), dtype=bool)
    for cid, ids in enumerate(allocations, start=1):
        mask = train_grade.isin(ids).to_numpy()
        if not mask.any() or np.any(used_rows & mask):
            die("Client assignment overlap or empty client")
        used_rows |= mask
        client_raw = train.loc[mask].copy()
        client_ready = ready["train"].loc[mask].copy()
        client_raw.to_csv(out_raw / f"client_{cid}.csv", index=False)
        client_ready.to_csv(out_ready / f"client_{cid}.csv", index=False)
        sources = (client_raw["source"].fillna("UNKNOWN").astype(str)
                   if "source" in client_raw else pd.Series(["UNKNOWN"]))
        audits.append({
            "client": cid, "rows": len(client_raw),
            "material_groups": client_raw[grade_key].nunique(),
            "dominant_source": sources.mode().iloc[0],
            "source_count": sources.nunique(),
            "carbon_min": client_raw["C"].min() if "C" in client_raw else np.nan,
            "carbon_max": client_raw["C"].max() if "C" in client_raw else np.nan,
            "target_mean": client_raw[target].mean(),
            "target_std": client_raw[target].std(),
        })
    if not used_rows.all():
        die("At least one training row was not allocated")

    audit = pd.DataFrame(audits)
    splits = pd.DataFrame([{
        "split": s, "records": len(df),
        "material_groups": df[grade_key].nunique(),
        "mean_tensile": df[target].mean(),
    } for s, df in raw.items()])
    # The above audits are a convenience, not a substitute for independent
    # audit of source/grade distribution shifts and test-set validity.
    with pd.ExcelWriter(output / "SteelBench_Balanced_Audit.xlsx", engine="openpyxl") as w:
        splits.to_excel(w, sheet_name="Split_Summary", index=False)
        audit.to_excel(w, sheet_name="Client_Summary", index=False)
        pd.DataFrame([{"client": i+1, "grade_id": g}
                      for i, ids in enumerate(allocations) for g in ids]).to_excel(
            w, sheet_name="Grade_Assignments", index=False)

    config = {
        "configuration": "B: grade-preserving, group-count-constrained allocation",
        "parent_configuration_A": str(A_BATCH),
        "grade_key": grade_key,
        "seed": SEED,
        "number_of_clients": NUM_CLIENTS,
        "minimum_groups_per_client": MIN_GROUPS_PER_CLIENT,
        "client_record_counts": audit["rows"].astype(int).tolist(),
        "client_grade_counts": audit["material_groups"].astype(int).tolist(),
        "split_record_counts": splits.set_index("split")["records"].astype(int).to_dict(),
        "preprocessing": "Same training-only fitted preprocessor and target scaler as Configuration A",
        "privacy_note": "Pooled training normalization is not federated/private preprocessing",
        "warning": "A large 159-row grade prevents simultaneous near-equal records and group counts; evaluate this non-IID structure explicitly",
    }
    (output / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nSTEELBENCH CONFIGURATION B COMPLETED")
    print("=" * 60)
    print("Original A batch:", A_BATCH)
    print("Rows and groups are unchanged across all four dataset splits.")
    print("\nSPLITS:\n", splits.to_string(index=False))
    print("\nCONFIGURATION B CLIENTS:\n", audit.to_string(index=False))
    print("\nIMPORTANT: A single large grade limits simultaneous balance of rows and grades.")
    print("Saved results:", output.resolve())
    print("NEXT: Upload SteelBench_Balanced_Audit.xlsx for review")


if __name__ == "__main__":
    main()
