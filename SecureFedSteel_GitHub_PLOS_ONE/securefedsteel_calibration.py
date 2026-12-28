"""SecureFedSteel SteelBench: leakage-aware prediction interval calibration audit.

This is a POST-HOC DIAGNOSTIC of previously saved split-conformal intervals.
It does not alter or recalibrate intervals; test labels are never used to tune them.

Requires completed FULL securefedsteel_steelbench.py results, including
individual_runs/*_intervals.csv, and SteelBench raw test partitions.

Windows:
  .\\.venv\\Scripts\\python.exe -u securefedsteel_calibration.py
  .\\.venv\\Scripts\\python.exe -u securefedsteel_calibration.py --quick
Optional:
  --batch "C:\\...\\results\\securefedsteel_steelbench\\batch_..."
  --a-batch "C:\\...\\steelbench_federated\\batch_..."
  --b-batch "C:\\...\\steelbench_federated\\configuration_B_balanced_..."

Reports coverage, interval width, group disparities and Wilson uncertainty bounds
by source and steel family. Sample counts less than 20 are explicitly flagged.
A nominal 90% split-conformal interval does not guarantee 90% coverage within
subgroups or under nonexchangeable grade/source shift.
"""
from __future__ import annotations
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
NOMINAL = 0.90


def newest(directory: Path, pattern="batch_*") -> Path:
    hits = [p for p in directory.glob(pattern) if p.is_dir()]
    if not hits:
        raise FileNotFoundError(f"No folder matching {pattern!r} inside {directory}")
    return max(hits, key=lambda p: p.stat().st_mtime)


def wilson(k, n, z=1.95996398454):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z*z/n
    centre = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return max(0., centre-half), min(1., centre+half)


def metric_rows(frame, keys, nominal):
    out = []
    for group, part in frame.groupby(keys, dropna=False, sort=True):
        if not isinstance(group, tuple):
            group = (group,)
        n = len(part)
        k = int(part["Covered"].sum())
        lo, hi = wilson(k, n)
        rec = dict(zip(keys, group))
        rec.update(N=n, Covered=k, PICP=k/n, Nominal=nominal,
                   Coverage_Gap=(k/n-nominal), Wilson95_L=lo,
                   Wilson95_U=hi, MPIW=float(part["Width"].mean()),
                   Mean_Absolute_Error=float(part["AbsError"].mean()),
                   Small_Group=(n < 20))
        out.append(rec)
    return out


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=None)
    parser.add_argument("--a-batch", type=Path, default=None)
    parser.add_argument("--b-batch", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="Audit first 16 scenarios only")
    parser.add_argument("--alpha", type=float, default=0.10)
    a = parser.parse_args()
    if not 0 < a.alpha < 1:
        parser.error("--alpha must be between 0 and 1")
    nominal = 1 - a.alpha
    batch = a.batch or newest(BASE/"results"/"securefedsteel_steelbench")
    root = BASE/"steelbench_federated"
    conf_a = a.a_batch or newest(root,"batch_*")
    conf_b = a.b_batch or newest(root,"configuration_B_balanced_*")
    final_path = batch / "final_results.csv"
    if not final_path.exists():
        raise FileNotFoundError(f"Missing {final_path}. Use a completed SteelBench batch")
    final = pd.read_csv(final_path)
    expected = {"Configuration", "Seed", "Attack", "Attack_Scale", "Malicious_N", "Method", "PICP", "MPIW"}
    if not expected.issubset(final.columns):
        raise ValueError(f"Missing columns in final_results.csv: {sorted(expected-set(final.columns))}")
    if not a.quick and len(final) != 520:
        raise ValueError(f"Expected 520 full results, found {len(final)}. Supply --batch for completed run")
    eval_data = {}
    for cfg, folder in [("A",conf_a),("B",conf_b)]:
        raw = pd.read_csv(folder/"raw_partitions"/"test.csv")
        for c in ("tensile_strength", "steel_family", "source", "grade_id"):
            if c not in raw.columns:
                raise ValueError(f"{cfg} test data missing required field {c!r}")
        eval_data[cfg] = raw.reset_index(drop=True)
    if not eval_data["A"].equals(eval_data["B"]):
        raise ValueError("A/B raw test records are not identical in order; refusing audit")
    selected = final.head(16) if a.quick else final
    records, per_scenario, missing = [], [], []
    for i, record in enumerate(selected.itertuples(index=False), 1):
        cfg = record.Configuration
        if cfg not in eval_data:
            raise ValueError(f"Unknown configuration {cfg}")
        tag = (f"{cfg}_seed{record.Seed}_{record.Attack}_scale{record.Attack_Scale:g}_"
               f"bad{record.Malicious_N}_{record.Method}")
        path = batch/"individual_runs"/(tag+"_intervals.csv")
        if not path.is_file():
            missing.append(str(path))
            continue
        iv = pd.read_csv(path)
        required_iv = ["Actual","Predicted","Lower","Upper"]
        if not set(required_iv).issubset(iv):
            raise ValueError(f"{path} missing interval columns")
        raw = eval_data[cfg]
        if len(iv) != len(raw):
            raise ValueError(f"{tag}: interval length {len(iv)} != raw test {len(raw)}")
        # Alignment check: protect against applying subgroup metadata to wrong rows.
        actual = pd.to_numeric(iv["Actual"],errors="coerce").to_numpy(float)
        reference = pd.to_numeric(raw["tensile_strength"],errors="coerce").to_numpy(float)
        if not np.allclose(actual,reference,atol=1e-3,rtol=1e-6,equal_nan=False):
            raise ValueError(f"{tag}: raw test target and interval actual differ in row order")
        numerical = iv[required_iv].to_numpy(dtype=float)
        if not np.isfinite(numerical).all():
            raise ValueError(f"{tag}: nonfinite interval values")
        if (iv["Upper"] < iv["Lower"]).any():
            raise ValueError(f"{tag}: negative interval width")
        frame = pd.DataFrame({
            "Configuration":cfg, "Seed":int(record.Seed), "Method":record.Method,
            "Attack":record.Attack,"Attack_Scale":float(record.Attack_Scale),
            "Malicious_N":int(record.Malicious_N),
            "Source":raw["source"].fillna("Unknown").astype(str).to_numpy(),
            "Steel_Family":raw["steel_family"].fillna("Unknown").astype(str).to_numpy(),
            "Grade_ID":raw["grade_id"].fillna("Unknown").astype(str).to_numpy(),
            "Covered":((iv["Actual"]>=iv["Lower"]) & (iv["Actual"]<=iv["Upper"])).to_numpy(dtype=int),
            "Width":(iv["Upper"]-iv["Lower"]).to_numpy(dtype=float),
            "AbsError":np.abs(iv["Actual"]-iv["Predicted"]).to_numpy(dtype=float)
        })
        observed_picp = frame["Covered"].mean()
        observed_mpiw = frame["Width"].mean()
        if abs(observed_picp-float(record.PICP))>1e-7 or abs(observed_mpiw-float(record.MPIW))>1e-3:
            raise ValueError(f"{tag}: calculated intervals disagree with saved final results")
        per_scenario.append({"Configuration":cfg,"Seed":int(record.Seed),"Attack":record.Attack,
                             "Attack_Scale":float(record.Attack_Scale),"Malicious_N":int(record.Malicious_N),
                             "Method":record.Method,"PICP":observed_picp,"MPIW":observed_mpiw,
                             "Coverage_Gap":observed_picp-nominal})
        records.append(frame)
        if i%25==0 or i==len(selected):
            print(f"Audited {i}/{len(selected)} scenarios",flush=True)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} interval files. First: {missing[0]}. "
                                "Need original completed experiment batch, not the Excel workbook alone.")
    data = pd.concat(records,ignore_index=True)
    per_scenario = pd.DataFrame(per_scenario)
    # Aggregate per-run subgroup metrics. Avoid pseudo-replication of test rows
    # when the same 270 test cases are reused across different random seeds.
    by_source = pd.DataFrame(metric_rows(data, ["Configuration","Seed","Method","Attack",
        "Attack_Scale","Malicious_N","Source"],nominal))
    by_family = pd.DataFrame(metric_rows(data, ["Configuration","Seed","Method","Attack",
        "Attack_Scale","Malicious_N","Steel_Family"],nominal))
    group_keys = ["Configuration","Attack","Attack_Scale","Malicious_N","Method"]
    avg = per_scenario.groupby(group_keys,dropna=False)[["PICP","MPIW","Coverage_Gap"]].agg(["mean","std"]).reset_index()
    avg.columns = ["_".join(x).rstrip("_") if isinstance(x,tuple) else x for x in avg.columns]
    # Equity gaps are computed within each seed/scenario across groups that have >=20 examples.
    disparities=[]
    for dim, df in [("source",by_source),("steel_family",by_family)]:
        for group, sub in df.groupby(group_keys+["Seed"],dropna=False):
            eligible = sub[sub["N"]>=20]
            if len(eligible)>=2:
                disparities.append(dict(zip(group_keys+["Seed"],group),Dimension=dim,
                    Eligible_Groups=len(eligible),Worst_Group_PICP=eligible["PICP"].min(),
                    Best_Group_PICP=eligible["PICP"].max(),
                    Coverage_Disparity=eligible["PICP"].max()-eligible["PICP"].min()))
    disparities = pd.DataFrame(disparities)
    out_root=BASE/"results"/"securefedsteel_calibration"
    out_root.mkdir(parents=True,exist_ok=True)
    out = out_root/ datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    idx=1
    while out.exists():
        out=out_root/(datetime.now().strftime("batch_%Y%m%d_%H%M%S")+f"_{idx}")
        idx+=1
    out.mkdir()
    frames={"Scenario_Coverage":per_scenario,"Mean_Std":avg,
            "By_Source":by_source,"By_Steel_Family":by_family,"Group_Disparity":disparities}
    for name, frame in frames.items():
        frame.to_csv(out/(name.lower()+".csv"),index=False)
    with pd.ExcelWriter(out/"SecureFedSteel_Calibration_Audit.xlsx",engine="openpyxl") as writer:
        for sheet, frame in frames.items():
            frame.to_excel(writer,sheet_name=sheet,index=False)
    (out/"configuration.json").write_text(json.dumps({"full_batch":str(batch),
        "config_a":str(conf_a),"config_b":str(conf_b),"alpha":a.alpha,
        "scenarios":len(per_scenario),"nominal_coverage":nominal,
        "statement":"Diagnostic only; no test-driven recalibration. Subgroups are not guaranteed conformal coverage."},indent=2))
    print("\nCOMPLETE: interval scenarios audited:",len(per_scenario),flush=True)
    print("Saved:",out/"SecureFedSteel_Calibration_Audit.xlsx",flush=True)
    print("Note: interval coverage under grade/source shift can fall below nominal 90%.",flush=True)

if __name__=="__main__":
    run()