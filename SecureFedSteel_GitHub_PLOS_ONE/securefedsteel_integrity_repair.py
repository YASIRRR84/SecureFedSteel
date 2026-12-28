"""SecureFedSteel: NON-DESTRUCTIVE dataset-integrity diagnosis and repair plan.

Run from C:\\Users\\Yasyr\\SecureFedSteel:
    .\\.venv\\Scripts\\python.exe -u securefedsteel_integrity_repair.py

Optional explicit paths:
    ... --a-batch "C:\\...\\batch_20261121_125934" --b-batch "C:\\...\\configuration_B_balanced_..."
    ... --nims-csv "E:\\My Paper\\Steel\\Datasets\\NIMS Fatigue.csv"

Does NOT overwrite, reassign, delete or repair original training/client/split files.
It generates an evidence-based repair PLAN, not an unverified automatic fix.
Requires pandas, numpy and openpyxl.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "calibration", "test")
NUMERIC_CANDIDATES = (
    "C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo", "V", "Al",
    "austenitize_T", "temper_T", "tensile_strength", "yield_strength",
    "elongation", "reduction_area", "hardness", "impact_J_avg",
)
CHEMISTRY = ("C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo", "V", "Al")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-batch", type=Path)
    parser.add_argument("--b-batch", type=Path)
    parser.add_argument("--nims-csv", type=Path)
    parser.add_argument("--out-root", type=Path,
                        default=BASE / "results" / "securefedsteel_integrity_repair")
    parser.add_argument("--quick", action="store_true", help="Limit console printing; perform all checks")
    return parser.parse_args()


def newest(root, pattern):
    matches = [p for p in root.glob(pattern) if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"No {pattern} folders found under {root}. Specify paths explicitly.")
    return max(matches, key=lambda p: p.stat().st_mtime)


def load_batch(path):
    part_dir = path / "raw_partitions"
    result = {}
    for name in list(SPLITS) + [f"client_{i}" for i in range(1, 6)]:
        filename = part_dir / f"{name}.csv"
        if not filename.is_file():
            raise FileNotFoundError(f"Missing required file: {filename}")
        result[name] = pd.read_csv(filename, low_memory=False)
    cfg_path = path / "configuration.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    return result, cfg


def standardize_column(series, col, digits=None):
    if col in NUMERIC_CANDIDATES:
        numeric = pd.to_numeric(series, errors="coerce")
        # Unparseable strings are not treated as missing: preserve to expose corruption.
        bad = series.notna() & numeric.isna() & series.astype(str).str.strip().ne("")
        result = pd.Series("<NA>", index=series.index, dtype="object")
        good = numeric.notna()
        if digits is None:
            result.loc[good] = numeric.loc[good].map(lambda x: format(float(x), ".17g"))
        else:
            result.loc[good] = numeric.loc[good].map(lambda x: format(round(float(x), digits), f".{digits}f"))
        result.loc[bad] = "<UNPARSEABLE>:" + series.loc[bad].astype(str).str.strip()
        return result.astype(str)
    text = series.astype("string").str.strip()
    return text.fillna("<NA>").replace("", "<NA>").astype(str)


def multiset(df, cols, digits=None):
    if not len(cols):
        raise ValueError("No columns available for matching")
    normalized = [standardize_column(df[c], c, digits) for c in cols]
    frame = pd.concat(normalized, axis=1)
    frame.columns = cols
    # Tuples, rather than truncated hashes, for evidence and exact multiplicity.
    return Counter(map(tuple, frame.itertuples(index=False, name=None)))


def differ_counts(left, right):
    return sum((left - right).values()), sum((right - left).values())


def create_mismatch_examples(a, b, columns, grade_col, level, limit=35):
    missing = a - b
    extra = b - a
    out = []
    for status, collection in (("Missing from clients", missing), ("Extra in clients", extra)):
        for tup, count in collection.most_common(limit):
            row = {"Comparison": level, "Issue": status, "Multiplicity": count}
            for name in (grade_col, "source", "steel_family", "tensile_strength", "C", "Cr", "Mo"):
                if name in columns:
                    row[name] = tup[columns.index(name)]
            out.append(row)
    return out


def verify_configuration(label, d, cfg):
    train = d["train"]
    clients = [d[f"client_{i}"] for i in range(1, 6)]
    combined = pd.concat(clients, ignore_index=True)
    key = cfg.get("group_key", "grade_id")
    if key not in train:
        key = "grade_id"
    if key not in train:
        raise ValueError(f"No grade ID in {label} training data")
    all_columns = sorted(set(train.columns) | set(combined.columns))
    common_cols = sorted(set(train.columns) & set(combined.columns))
    columns_equal = set(train.columns) == set(combined.columns)
    checks = []
    examples = []
    for digits, title in ((None, "Exact parsed numeric/text values"),
                          (10, "Numerics rounded to 10 decimal places"),
                          (7, "Numerics rounded to 7 decimal places"),
                          (4, "Numerics rounded to 4 decimal places")):
        left = multiset(train, common_cols, digits)
        right = multiset(combined, common_cols, digits)
        absent, added = differ_counts(left, right)
        checks.append({"Configuration": label, "Comparison": title,
                       "Train_Rows": len(train), "Client_Rows": len(combined),
                       "Columns_Identical": columns_equal,
                       "Missing_From_Clients": absent, "Extra_In_Clients": added,
                       "Multiset_Equal": absent == 0 and added == 0 and columns_equal,
                       "Notes": "CSV serialization can alter tiny float digits" if digits is None else "Diagnostic tolerance, not permission to alter data"})
        if digits in (None, 7) and (absent or added):
            examples.extend(create_mismatch_examples(left, right, common_cols, key, title))
    if not columns_equal:
        checks.append({"Configuration": label, "Comparison": "Column schema differences",
                       "Train_Rows": len(train), "Client_Rows": len(combined),
                       "Columns_Identical": False, "Missing_From_Clients": None,
                       "Extra_In_Clients": None, "Multiset_Equal": False,
                       "Notes": f"Training-only columns: {sorted(set(train)-set(combined))}; client-only columns: {sorted(set(combined)-set(train))}"})
    grade_sets = {}
    train_grades = set(train[key].dropna().astype(str).str.strip())
    for i, frame in enumerate(clients, 1):
        if key not in frame:
            raise ValueError(f"Client {i} lacks {key}")
        grade_sets[i] = set(frame[key].dropna().astype(str).str.strip())
    duplicated_groups = set()
    seen = set()
    for subset in grade_sets.values():
        duplicated_groups.update(seen & subset)
        seen.update(subset)
    grade_metrics = [{"Configuration": label, "Metric": "Train group count", "Value": len(train_grades)},
                     {"Configuration": label, "Metric": "Client union group count", "Value": len(seen)},
                     {"Configuration": label, "Metric": "Groups absent from clients", "Value": len(train_grades - seen)},
                     {"Configuration": label, "Metric": "Groups not in train", "Value": len(seen - train_grades)},
                     {"Configuration": label, "Metric": "Groups assigned to multiple clients", "Value": len(duplicated_groups)}]
    for split in SPLITS:
        subset = set(d[split][key].dropna().astype(str).str.strip())
        for other in SPLITS:
            if split < other:
                other_subset = set(d[other][key].dropna().astype(str).str.strip())
                grade_metrics.append({"Configuration": label, "Metric": f"Grade overlap: {split}/{other}",
                                      "Value": len(subset & other_subset)})
    missing_ids = []
    for name, frame in d.items():
        if key in frame:
            missing_ids.append({"Configuration": label, "File": name, "Missing_Grade_ID": int(frame[key].isna().sum()),
                                "Rows": len(frame), "Unique_Grades": int(frame[key].nunique(dropna=True))})
    return checks, examples, grade_metrics, missing_ids


def cross_config(a, b):
    result = []
    cols = sorted(set(a["test"].columns) & set(b["test"].columns))
    for name in SPLITS:
        columns = sorted(set(a[name].columns) & set(b[name].columns))
        for digits in (None, 7):
            aa = multiset(a[name], columns, digits)
            bb = multiset(b[name], columns, digits)
            miss, extra = differ_counts(aa, bb)
            result.append({"Split": name, "Numeric_Decimals": "Exact" if digits is None else digits,
                           "A_Rows": len(a[name]), "B_Rows": len(b[name]),
                           "A_Only": miss, "B_Only": extra,
                           "Same_Columns": set(a[name].columns) == set(b[name].columns),
                           "Equal": miss == 0 and extra == 0 and set(a[name].columns) == set(b[name].columns)})
    return result


def nims_overlap_screen(a, nims_csv):
    if nims_csv is None or not nims_csv.is_file():
        return ([{"Status": "NOT_CHECKED", "Explanation": "NIMS Fatigue.csv not found; provide --nims-csv"}], [])
    old = pd.read_csv(nims_csv, low_memory=False)
    common = [c for c in CHEMISTRY if c in old.columns and c in a["train"].columns]
    if len(common) < 5:
        return ([{"Status": "INSUFFICIENT_FIELDS", "Common_Elements": ",".join(common)}], [])
    def make_keys(data):
        x = data[common].apply(pd.to_numeric, errors="coerce")
        valid = x.notna().all(axis=1)
        keys = [tuple(row) for row in x.loc[valid].round(4).itertuples(index=False, name=None)]
        return pd.DataFrame({"row_idx": x.index[valid].to_numpy(), "key": keys})
    old_keys = make_keys(old)
    old_by_key = {}
    for row in old_keys.itertuples(index=False):
        old_by_key.setdefault(row.key, []).append(int(row.row_idx))
    results = []
    candidates = []
    for split in SPLITS:
        new_keys = make_keys(a[split])
        matched = 0
        for r in new_keys.itertuples(index=False):
            other_indices = old_by_key.get(r.key, [])
            if not other_indices:
                continue
            matched += 1
            steel_row = a[split].iloc[r.row_idx]
            for old_idx in other_indices[:3]:
                other_row = old.iloc[old_idx]
                entry = {"Split": split, "SteelBench_Row_Zero_Based": int(r.row_idx),
                         "NIMS_Row_Zero_Based": int(old_idx),
                         "Common_Elements": ",".join(common),
                         "Rounded_Composition_Key": "|".join(map(str, r.key)),
                         "SteelBench_Grade": str(steel_row.get("grade_id", "")),
                         "SteelBench_Source": str(steel_row.get("source", "")),
                         "SteelBench_Tensile": steel_row.get("tensile_strength", np.nan),
                         "NIMS_Tensile": other_row.get("Tensile", np.nan),
                         "Interpretation": "CANDIDATE ONLY: composition match is not proof of specimen overlap"}
                x = pd.to_numeric(pd.Series([entry["SteelBench_Tensile"]]), errors="coerce").iloc[0]
                y = pd.to_numeric(pd.Series([entry["NIMS_Tensile"]]), errors="coerce").iloc[0]
                entry["Absolute_Target_Difference_If_Comparable"] = abs(x-y) if pd.notna(x) and pd.notna(y) else np.nan
                candidates.append(entry)
        results.append({"Split": split, "SteelBench_Valid_Composition_Rows": len(new_keys),
                        "Matched_SteelBench_Rows": matched,
                        "Unique_Shared_Compositions": len(set(new_keys.key) & set(old_keys.key)),
                        "NIMS_Valid_Rows": len(old_keys), "Common_Elements": ",".join(common),
                        "Status": "CANDIDATE MATCHES" if matched else "NONE FOUND"})
    return results, candidates


def save_report(tables, meta, out_root):
    out_root.mkdir(parents=True, exist_ok=True)
    folder = out_root / f"batch_{datetime.now():%Y%m%d_%H%M%S}"
    counter = 1
    while folder.exists():
        folder = out_root / f"batch_{datetime.now():%Y%m%d_%H%M%S}_{counter}"
        counter += 1
    folder.mkdir()
    output = folder / "SecureFedSteel_Integrity_Repair_Audit.xlsx"
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / (name.lower() + ".csv"), index=False)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, rows in tables.items():
            frame = pd.DataFrame(rows)
            if frame.empty:
                frame = pd.DataFrame({"Result": ["No rows to report"]})
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
            for column in ws.columns:
                width = max(len(str(cell.value)) for cell in list(column)[:100] if cell.value is not None)
                ws.column_dimensions[column[0].column_letter].width = min(max(width + 2, 12), 55)
    (folder / "configuration.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return output


def main():
    args = cli()
    root = BASE / "steelbench_federated"
    paths = {"A": args.a_batch or newest(root, "batch_*"),
             "B": args.b_batch or newest(root, "configuration_B_balanced_*")}
    print("\nSECUREFEDSTEEL NON-DESTRUCTIVE INTEGRITY REPAIR AUDIT", flush=True)
    for label, path in paths.items():
        print(f"Configuration {label}: {path}", flush=True)
    loaded = {label: load_batch(path) for label, path in paths.items()}
    checks, issues, grades, missing_ids = [], [], [], []
    for label, (parts, cfg) in loaded.items():
        q, mismatch, g, mi = verify_configuration(label, parts, cfg)
        checks.extend(q); issues.extend(mismatch); grades.extend(g); missing_ids.extend(mi)
    across = cross_config(loaded["A"][0], loaded["B"][0])
    nims = args.nims_csv
    if nims is None:
        matches = sorted(Path(r"E:\My Paper\Steel\Datasets").rglob("NIMS Fatigue.csv"))
        nims = matches[0] if matches else None
    overlap, candidates = nims_overlap_screen(loaded["A"][0], nims)
    recommendations = []
    for label in ("A", "B"):
        subset = [x for x in checks if x["Configuration"] == label and "Column schema" not in x["Comparison"]]
        exact = next(x for x in subset if x["Comparison"] == "Exact parsed numeric/text values")
        relaxed = next(x for x in subset if x["Comparison"] == "Numerics rounded to 7 decimal places")
        if exact["Multiset_Equal"]:
            status = "PASS: no row reconstruction mismatch"
            action = "No repair; preserve source files. Earlier audit likely used string formatting/serialization differences."
        elif relaxed["Multiset_Equal"]:
            status = "PRECISION-ONLY: matches to 7 decimal places"
            action = "No data repair. Update prior audit fingerprinting to compare parsed numeric values with explicit tolerance."
        else:
            status = "UNRESOLVED: records differ beyond 7-decimal comparison"
            action = "Inspect Missing_Extra_Rows and file schema; investigate original allocation before using the results for manuscript claims. Do not auto-create replacement clients."
        recommendations.append({"Configuration": label, "Diagnostic_Status": status, "Recommended_Action": action})
    recommendation = ("Candidate composition overlap exists; verify provenance, targets and processing parameters before calling SteelBench independent."
                      if any(int(x.get("Matched_SteelBench_Rows", 0)) for x in overlap) else
                      "No composition overlap detected with this matching rule; cannot prove dataset independence.")
    recommendations.append({"Configuration": "Both", "Diagnostic_Status": "External data independence not proven",
                            "Recommended_Action": recommendation})
    if any(int(x.get("Missing_Grade_ID", 0)) for x in missing_ids):
        recommendations.append({"Configuration": "Both", "Diagnostic_Status": "Missing grade IDs", "Recommended_Action": "Audit the generated group identifiers; do not silently merge unidentified material records."})
    tables = {"Reconstruction_Checks": checks,
              "Missing_Extra_Rows": issues,
              "Grade_Integrity": grades,
              "Missing_Grade_IDs": missing_ids,
              "A_B_Split_Comparison": across,
              "NIMS_Overlap_Screen": overlap,
              "Overlap_Candidates": candidates,
              "Repair_Plan": recommendations}
    metadata = {"purpose": "Non-destructive forensic audit and proposed repair plan",
                "input_A": str(paths["A"]), "input_B": str(paths["B"]),
                "nims_comparison_file": str(nims) if nims else None,
                "disclaimer": "No original or experiment files were modified. Candidate matches do not prove duplicate observations."}
    report = save_report(tables, metadata, args.out_root)
    print("\nROW RECONSTRUCTION:")
    for item in recommendations[:2]:
        print(item["Configuration"], item["Diagnostic_Status"])
    print("\nNIMS CANDIDATE OVERLAP:")
    for item in overlap:
        print(item)
    print("\nExcel report:", report, flush=True)
    print("No existing datasets or experiment files were modified.", flush=True)


if __name__ == "__main__":
    main()
