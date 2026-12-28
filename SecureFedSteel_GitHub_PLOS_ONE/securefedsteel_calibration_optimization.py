"""SecureFedSteel: validation-selected interval-scale optimization.

The existing trained model is reproduced for each selected SteelBench scenario,
checked against saved test predictions, and its conformal interval scaling is
selected using grade-disjoint VALIDATION subsets only. The untouched CALIBRATION
split sets the final quantile; TEST labels are used only to report coverage.

Run from your SecureFedSteel project folder:
  .\\.venv\\Scripts\\python.exe -u securefedsteel_calibration_optimization.py --quick
  .\\.venv\\Scripts\\python.exe -u securefedsteel_calibration_optimization.py

Requires the original securefedsteel_steelbench.py,
securefedsteel_proposed.py, and securefedsteel_calibration_refinement.py.
This is an exploratory efficiency study, not a guarantee of conditional
coverage or end-to-end private federated learning.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

import securefedsteel_steelbench as sb
import securefedsteel_calibration_refinement as previous

BASE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="6-model smoke test")
    p.add_argument("--original-batch", type=Path, default=None)
    p.add_argument("--a-batch", type=Path, default=None)
    p.add_argument("--b-batch", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 21, 42, 52, 62])
    p.add_argument("--attack-scales", type=float, nargs="+", default=[5.0, 10.0])
    p.add_argument("--malicious-counts", type=int, nargs="+", default=[1, 2])
    p.add_argument("--attacks", nargs="+", choices=list(sb.ATTACKS), default=list(sb.ATTACKS))
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--prediction-atol", type=float, default=0.02)
    p.add_argument("--min-pseudo-cal", type=int, default=20)
    p.add_argument("--out-dir", type=Path,
                   default=BASE / "results" / "securefedsteel_calibration_optimization")
    a = p.parse_args()
    if a.quick:
        a.seeds = [42]
        a.attack_scales = [5.0]
        a.malicious_counts = [1, 2]
    if not (0 < a.alpha < 1):
        p.error("alpha must lie in (0,1)")
    return a


def split_validation(raw, seed):
    """Three disjoint grade sets: difficulty fit, pseudo-cal, pseudo-eval."""
    grades = raw["grade_id"].fillna("Unknown").astype(str).to_numpy()
    if len(np.unique(grades)) < 8:
        raise ValueError("Insufficient validation grade groups for a three-way split")
    idx = np.arange(len(raw))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.55, random_state=seed)
    fit_index, remaining = next(splitter.split(idx, groups=grades))
    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 103)
    cal_relative, eval_relative = next(splitter2.split(remaining, groups=grades[remaining]))
    a, b, c = fit_index, remaining[cal_relative], remaining[eval_relative]
    if min(len(a), len(b), len(c)) < 5:
        raise ValueError("Validation group split too small")
    if any(set(grades[x]) & set(grades[y]) for x, y in ((a,b),(a,c),(b,c))):
        raise AssertionError("Validation grade leakage")
    return a, b, c


def difficulty_features(ready, raw, features):
    """Feature matrix plus SOURCE as a categorical predictor of residual scale.
    All encoder levels are declared across the 3 validation/calibration/test
    datasets using metadata only, without using their target values.
    """
    x = ready[features].copy().reset_index(drop=True)
    source = raw["source"].fillna("Unknown").astype(str).reset_index(drop=True)
    cats = pd.get_dummies(source, prefix="Origin", dtype=float)
    return pd.concat([x, cats], axis=1)


def matrices(ds, features):
    names = ("validation", "calibration", "test")
    frames = {k: difficulty_features(ds["ready"][k], ds["raw"][k], features)
              for k in names}
    union_cols = sorted(set().union(*(set(df.columns) for df in frames.values())))
    arrays = {key: df.reindex(columns=union_cols, fill_value=0).to_numpy(dtype=float)
              for key, df in frames.items()}
    for key, x in arrays.items():
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite difficulty features in {key}")
    return arrays


def floor_and_clip(d_fit, raw_fit, qlow, qhigh):
    """Bound raw difficulty predictions using FIT-ONLY difficulty distribution."""
    bounds = np.quantile(np.asarray(d_fit, float), [qlow, qhigh])
    low = max(float(bounds[0]), 1.0)
    high = max(float(bounds[1]), low)
    return low, high


def difficulty_predict(train_x, train_y, other_x, seed, leaf, shrink):
    """Return positive residual scales, anchored to FIT median.
    Model is trained only on fit partition of validation data.
    """
    train_y = np.asarray(train_y, float)
    if leaf == 0:
        median = max(float(np.median(train_y)), 1.0)
        return np.full(len(other_x), median, dtype=float)
    reg = RandomForestRegressor(n_estimators=90, min_samples_leaf=leaf,
                                random_state=seed, n_jobs=1)
    reg.fit(train_x, train_y)
    fitted = np.maximum(reg.predict(train_x), 1.0)
    raw_pred = np.maximum(reg.predict(other_x), 1.0)
    lower, upper = floor_and_clip(fitted, train_y, 0.10, 0.90)
    clipped = np.clip(raw_pred, lower, upper)
    anchor = max(float(np.median(train_y)), 1.0)
    return (1.0 - shrink) * anchor + shrink * clipped


def conformal_radius(residuals_cal, difficulty_cal, difficulty_eval, alpha):
    norm_scores = np.asarray(residuals_cal, float) / np.maximum(difficulty_cal, 1e-9)
    q = previous.exact_q(norm_scores, alpha)
    if not np.isfinite(q):
        raise ValueError("Insufficient pseudo-calibration observations for finite conformal quantile")
    return q * difficulty_eval


def optimize_on_validation(x_val, residuals_val, raw_val, seed, alpha, minimum):
    fit, pseudo_cal, pseudo_eval = split_validation(raw_val, seed)
    if len(pseudo_cal) < minimum:
        raise ValueError(f"Pseudo-calibration split has only {len(pseudo_cal)} rows; "
                         f"minimum is {minimum}; reduce --min-pseudo-cal only with justification")
    y = np.asarray(residuals_val, float)
    candidates = [(0, 0.0)] + [(leaf, shrink) for leaf in (5, 12, 24)
                             for shrink in (0.5, 1.0)]
    scored = []
    for leaf, shrink in candidates:
        x_other = np.concatenate([x_val[pseudo_cal], x_val[pseudo_eval]], axis=0)
        d_all = difficulty_predict(x_val[fit], y[fit], x_other, seed, leaf, shrink)
        d_cal, d_eval = d_all[:len(pseudo_cal)], d_all[len(pseudo_cal):]
        radii = conformal_radius(y[pseudo_cal], d_cal, d_eval, alpha)
        covered = y[pseudo_eval] <= radii
        coverage = float(covered.mean())
        width = float(2 * radii.mean())
        # Constrain to nominal coverage on validation, then choose shortest;
        # when none achieves it, choose smallest shortfall then width.
        scored.append({"leaf": leaf, "shrink": shrink,
                       "Validation_PICP": coverage, "Validation_MPIW": width,
                       "Validation_Shortfall": max(0.0, 1-alpha-coverage),
                       "PseudoFit_N": len(fit), "PseudoCal_N": len(pseudo_cal),
                       "PseudoEval_N": len(pseudo_eval)})
    scored.sort(key=lambda row: (row["Validation_Shortfall"], row["Validation_MPIW"]))
    return scored[0], scored


def final_scale(x_val, residuals_val, x_cal, x_test, seed, leaf, shrink):
    # Refit the scale estimator on ALL VALIDATION data, after selecting its
    # hyperparameters using ONLY validation subsets. Calibration labels are
    # untouched at this point.
    x_all = np.concatenate([x_cal, x_test], axis=0)
    scales = difficulty_predict(x_val, residuals_val, x_all, seed, leaf, shrink)
    return scales[:len(x_cal)], scales[len(x_cal):]


def scenario(cfg, ds, features, init, seed, attack, strength, bad,
             model_cfg, original, alpha, tol, min_pseudo_cal):
    train = ds["ready"]["train"]
    train_y = train["target_original"].to_numpy(dtype=float)
    ymean, ystd = float(train_y.mean()), float(train_y.std(ddof=0))
    model = previous.train_proposed(ds, features, init, seed, attack, strength, bad, model_cfg)
    tag = f"{cfg}_seed{seed}_{attack}_scale{strength:g}_bad{bad}_SecureFedSteel"
    test_pred, diff = previous.compare_existing(
        model, ds, features, ymean, ystd, original, tag, tol)
    cal_pred = sb.predict(model, ds["ready"]["calibration"], features, ymean, ystd)
    val_pred = sb.predict(model, ds["ready"]["validation"], features, ymean, ystd)
    y_val = ds["ready"]["validation"]["target_original"].to_numpy(float)
    y_cal = ds["ready"]["calibration"]["target_original"].to_numpy(float)
    y_test = ds["ready"]["test"]["target_original"].to_numpy(float)
    abs_val = np.abs(y_val - val_pred)
    abs_cal = np.abs(y_cal - cal_pred)
    mx = matrices(ds, features)
    best, grid = optimize_on_validation(mx["validation"], abs_val,
                                         ds["raw"]["validation"], seed, alpha, min_pseudo_cal)
    d_cal, d_test = final_scale(mx["validation"], abs_val, mx["calibration"],
                                mx["test"], seed, best["leaf"], best["shrink"])
    q = previous.exact_q(abs_cal / d_cal, alpha)
    if not np.isfinite(q):
        raise ValueError("Insufficient final calibration data")
    radius_opt = q * d_test
    radius_global = np.full(len(test_pred), previous.exact_q(abs_cal, alpha))
    rows, groups, intervals = [], [], []
    common = {"Configuration": cfg, "Seed": seed, "Attack": attack,
              "Attack_Scale": strength, "Malicious_N": bad,
              "Selection_Leaf": best["leaf"], "Selection_Shrink": best["shrink"],
              "Selection_Validation_PICP": best["Validation_PICP"],
              "Selection_Validation_MPIW": best["Validation_MPIW"],
              "Reproduction_MaxAbsDiff": diff}
    raw_test = ds["raw"]["test"]
    for name, rad in (("Global", radius_global), ("OptimizedNormalized", radius_opt)):
        covered = (y_test >= test_pred-rad) & (y_test <= test_pred+rad)
        rec = {**common, "Method": name, "N_Test": len(y_test),
               "PICP": float(covered.mean()), "MPIW": float(2*np.mean(rad)),
               "MAE": float(np.abs(y_test-test_pred).mean()),
               "Coverage_Gap": float(covered.mean()-(1-alpha))}
        rows.append(rec)
        if name == "OptimizedNormalized":
            for key, dim in (("source", "Source"), ("steel_family", "Steel_Family")):
                for group in pd.Series(raw_test[key]).fillna("Unknown").astype(str).unique():
                    mask = raw_test[key].fillna("Unknown").astype(str).to_numpy() == group
                    groups.append({**common, "Dimension": dim, "Group": group,
                                   "N": int(mask.sum()), "PICP": float(covered[mask].mean()),
                                   "MPIW": float(2 * rad[mask].mean())})
        intervals.append(pd.DataFrame({
            "Method": name, "Actual": y_test, "Prediction": test_pred,
            "Lower": test_pred-rad, "Upper": test_pred+rad,
            "Source": raw_test["source"].to_numpy(),
            "Steel_Family": raw_test["steel_family"].to_numpy(),
            "Grade_ID": raw_test["grade_id"].to_numpy()
        }))
    for item in grid:
        item.update({k: common[k] for k in ("Configuration", "Seed", "Attack", "Attack_Scale", "Malicious_N")})
        item["Selected"] = (item["leaf"] == best["leaf"] and item["shrink"] == best["shrink"])
    return rows, groups, grid, pd.concat(intervals, ignore_index=True)


def model_config(original):
    model_cfg = SimpleNamespace(
        rounds=20, local_epochs=5, lr=0.003, attack_start=6,
        lambda_distance=0.8, lambda_temporal=0.4,
        clip_multiplier=2.0, min_reliability=0.10,
        max_client_weight=0.40, max_distance_score=10.0,
        max_temporal_score=2.0, server_lr=1.0)
    cfg_file = original / "configuration.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        for k, v in vars(model_cfg).items():
            if k in cfg and not np.isclose(float(cfg[k]), float(v)):
                raise ValueError(f"Original training parameter {k} differs: {cfg[k]} vs {v}")
    return model_cfg


def main():
    a = parse_args()
    torch.set_num_threads(2)
    paths, original = previous.ordered_paths(a)
    datasets, features = sb.load_configs(paths)
    cfg = model_config(original)
    root = sb.batch_dir(a.out_dir)
    print("\nSECUREFEDSTEEL CALIBRATION OPTIMIZATION", flush=True)
    print("Original experiment:", original, flush=True)
    print("Results folder:", root, flush=True)
    print("Validation selects scale settings; calibration sets quantile; test reports metrics.", flush=True)
    metrics, subgroup, selection = [], [], []
    specs_all = [(attack, scale, count) for attack in a.attacks
                 for scale in a.attack_scales for count in a.malicious_counts]
    try:
        for seed in a.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            init = copy.deepcopy(sb.MLP(len(features)).state_dict())
            for config, ds in datasets.items():
                if a.quick:
                    specs = [("none", 0.0, 0), ("sign_flip", 5.0, 1),
                             ("gaussian_noise", 5.0, 2)]
                else:
                    specs = [("none", 0.0, 0)] + specs_all
                for attack, strength, count in specs:
                    r, g, sel, interval = scenario(config, ds, features, init, seed,
                                                   attack, strength, count, cfg, original,
                                                   a.alpha, a.prediction_atol, a.min_pseudo_cal)
                    metrics.extend(r)
                    subgroup.extend(g)
                    selection.extend(sel)
                    label = f"{config}_seed{seed}_{attack}_scale{strength:g}_bad{count}"
                    interval.to_csv(root / "individual_runs" / f"{label}_optimized_intervals.csv", index=False)
                    pd.DataFrame(metrics).to_csv(root / "scenario_metrics.csv", index=False)
                    pd.DataFrame(subgroup).to_csv(root / "subgroup_coverage.csv", index=False)
                    pd.DataFrame(selection).to_csv(root / "validation_selection.csv", index=False)
                    ours = r[1]; base = r[0]
                    print(f"{label}: global={base['PICP']:.3f}/{base['MPIW']:.1f} "
                          f"optimized={ours['PICP']:.3f}/{ours['MPIW']:.1f} "
                          f"leaf={ours['Selection_Leaf']} shrink={ours['Selection_Shrink']}", flush=True)
    finally:
        if metrics:
            result = pd.DataFrame(metrics)
            grouping = ["Configuration", "Attack", "Attack_Scale", "Malicious_N", "Method"]
            summary = result.groupby(grouping, dropna=False)[["PICP", "MPIW", "MAE", "Coverage_Gap"]].agg(["mean", "std"]).reset_index()
            summary.columns = ["_".join(x).rstrip("_") if isinstance(x, tuple) else x for x in summary.columns]
            summary.to_csv(root / "statistical_summary.csv", index=False)
            pair = result.pivot_table(index=["Configuration", "Seed", "Attack", "Attack_Scale", "Malicious_N"],
                                      columns="Method", values=["PICP", "MPIW"], aggfunc="first")
            pair.columns = ["_".join(x) for x in pair.columns]
            pair = pair.reset_index()
            pair.to_csv(root / "paired_comparison.csv", index=False)
            with pd.ExcelWriter(root / "SecureFedSteel_Calibration_Optimization.xlsx", engine="openpyxl") as writer:
                result.to_excel(writer, sheet_name="Scenario_Metrics", index=False)
                summary.to_excel(writer, sheet_name="Mean_Std", index=False)
                pd.DataFrame(subgroup).to_excel(writer, sheet_name="Subgroup_Coverage", index=False)
                pd.DataFrame(selection).to_excel(writer, sheet_name="Validation_Selection", index=False)
                pair.to_excel(writer, sheet_name="Paired_Comparison", index=False)
            (root / "configuration.json").write_text(json.dumps({
                "original_batch": str(original), "configuration_A": str(paths["A"]),
                "configuration_B": str(paths["B"]), "seeds": a.seeds,
                "attack_scales": a.attack_scales, "attacks": a.attacks,
                "malicious_counts": a.malicious_counts, "quick": a.quick,
                "alpha": a.alpha, "min_pseudo_cal": a.min_pseudo_cal,
                "scenario_count": len(result)//2,
                "methodology": "Selection on grade-disjoint validation tripartition; recalibrated using calibration only; final test labels for reporting only",
                "privacy_warning": "Pooled train-only normalization; not fully private FL",
                "coverage_warning": "Finite-sample marginal coverage assumes calibration/test exchangeability; no subgroup guarantee"
            }, indent=2), encoding="utf-8")
            clean = summary[summary["Attack"] == "none"]
            if not clean.empty:
                fig, ax = plt.subplots(figsize=(9, 5))
                for k in ("A", "B"):
                    q = clean[clean["Configuration"] == k]
                    ax.plot(q["Method"], q["PICP_mean"], "o-", label=f"Configuration {k}")
                ax.axhline(1-a.alpha, linestyle="--", color="gray", label="Nominal")
                ax.set_ylim(0, 1.05)
                ax.set_ylabel("Test interval coverage (PICP)")
                ax.legend()
                fig.tight_layout()
                fig.savefig(root / "clean_coverage_optimized.png", dpi=220)
                plt.close(fig)
            print("\nCOMPLETE:", len(result)//2, "model scenarios", flush=True)
            print("WORKBOOK:", root / "SecureFedSteel_Calibration_Optimization.xlsx", flush=True)
            print("No test-label optimization was performed.", flush=True)


if __name__ == "__main__":
    main()
