"""SecureFedSteel SteelBench conformal calibration refinement (research experiment).

Runs selected SecureFedSteel models again with the SAME original 20-round
configuration and splits, checks their predictions against previous saved
outputs, and compares interval calibration methods without test-label tuning.

PowerShell:
  .\\.venv\\Scripts\\python.exe -u securefedsteel_calibration_refinement.py --quick
  .\\.venv\\Scripts\\python.exe -u securefedsteel_calibration_refinement.py

Place beside securefedsteel_steelbench.py and securefedsteel_proposed.py.
The original SteelBench batch must retain individual_runs/*_intervals.csv.
Outputs are placed in a NEW timestamped folder; no original result is changed.

IMPORTANT: conditional/source conformal coverage is not guaranteed without
within-group exchangeability; validation-based difficulty learning is
exploratory, and the server still uses pooled train-only normalization.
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

# Reuse the same trained model, attacks and aggregation as the original study.
import securefedsteel_steelbench as sb
from securefedsteel_proposed import aggregate as robust_aggregate

BASE = Path(__file__).resolve().parent
METHODS = ("Global", "Normalized", "SourceConditional", "FamilyConditional", "HierarchicalFallback")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="6 scenario smoke test; one seed")
    p.add_argument("--original-batch", type=Path, default=None,
                   help="Full SteelBench batch with original interval CSV files")
    p.add_argument("--a-batch", type=Path, default=None)
    p.add_argument("--b-batch", type=Path, default=None)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--min-group", type=int, default=20,
                   help="Minimum calibration records for a conditional quantile")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 21, 42, 52, 62])
    p.add_argument("--attack-scales", type=float, nargs="+", default=[5.0, 10.0])
    p.add_argument("--malicious-counts", type=int, nargs="+", default=[1, 2])
    p.add_argument("--attacks", nargs="+", choices=list(sb.ATTACKS),
                   default=list(sb.ATTACKS))
    p.add_argument("--prediction-atol", type=float, default=0.02,
                   help="Absolute tolerance for reproducing saved TEST predictions")
    p.add_argument("--out-dir", type=Path, default=BASE / "results" / "securefedsteel_calibration_refinement")
    a = p.parse_args()
    if not (0 < a.alpha < 1) or a.min_group < 1:
        p.error("alpha must lie in (0,1); min-group must be positive")
    if not a.seeds or not a.attack_scales or not a.malicious_counts:
        p.error("At least one seed, scale and malicious-client count required")
    if any(n not in (1, 2) for n in a.malicious_counts):
        p.error("Only one or two malicious clients supported")
    if a.quick:
        a.seeds, a.attack_scales, a.malicious_counts = [42], [5.0], [1, 2]
    return a


def ordered_paths(args):
    root = BASE / "steelbench_federated"
    a_dir = args.a_batch or sb.discover_batch(root, "batch_*")
    b_dir = args.b_batch or sb.discover_batch(root, "configuration_B_balanced_*")
    original = args.original_batch or sb.discover_batch(
        BASE / "results" / "securefedsteel_steelbench", "batch_*")
    if not (original / "individual_runs").is_dir():
        raise FileNotFoundError("Original batch needs individual_runs/*.csv: " + str(original))
    return {"A": a_dir, "B": b_dir}, original


def exact_q(scores, alpha):
    """Split conformal higher finite-sample quantile; inf if n is too small."""
    values = np.asarray(scores, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return np.inf
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(values)[k - 1]) if k <= n else float("inf")


def conditional_radii(scores, cal_group, test_group, global_q, alpha, minimum):
    """Quantiles fit on calibration data ONLY; unseen/small groups use global."""
    gcal = pd.Series(cal_group).fillna("Unknown").astype(str).to_numpy()
    gtest = pd.Series(test_group).fillna("Unknown").astype(str).to_numpy()
    result = np.full(len(gtest), global_q, dtype=np.float64)
    source = np.full(len(gtest), "global", dtype=object)
    counts = {}
    for group in np.unique(gcal):
        ids = gcal == group
        n = int(ids.sum())
        counts[group] = n
        if n < minimum:
            continue
        q = exact_q(np.asarray(scores)[ids], alpha)
        if not np.isfinite(q):
            continue
        use = gtest == group
        result[use] = q
        source[use] = group
    return result, source, counts


def train_proposed(ds, features, initial, seed, attack, scale, n_bad, config):
    """Same 20-round loop as original sb.execute; returns trained MLP."""
    model = sb.MLP(len(features))
    model.load_state_dict(copy.deepcopy(initial))
    clients = [sb.tensor_features(frame, features) for frame in ds["clients"]]
    sizes = [len(x[0]) for x in clients]
    bad = list(range(5 - n_bad, 5)) if n_bad else []
    previous = [None] * 5
    attack_seed = (seed * 100000 + int(scale * 100) * 10
                   + n_bad + sum(map(ord, attack)))
    rng = np.random.default_rng(attack_seed)
    for rnd in range(1, config.rounds + 1):
        current = copy.deepcopy(model.state_dict())
        honest = [sb.train_local(current, xy, len(features), config) for xy in clients]
        honest_ids = [i for i in range(5) if i not in bad]
        ref_norm = float(torch.stack([
            torch.linalg.vector_norm(honest[i]) for i in honest_ids
        ]).median())
        updates = []
        for i, update in enumerate(honest):
            if attack != "none" and rnd >= config.attack_start and i in bad:
                update = sb.poison(update, attack, scale, rng, ref_norm)
            updates.append(update)
        new_state, _ = robust_aggregate(
            current, updates, sizes, "secure", previous, config)
        model.load_state_dict(new_state)
        previous = [x.detach().clone() for x in updates]
    return model


def evaluate_intervals(y, predicted, radius, label, raw, settings):
    radius = np.asarray(radius, dtype=np.float64)
    if not np.isfinite(radius).all() or (radius < 0).any():
        raise ValueError(f"Nonfinite/negative conformal radii: {label}")
    lo, hi = predicted - radius, predicted + radius
    covered = (y >= lo) & (y <= hi)
    result = {
        **settings, "CalibrationMethod": label, "N_Test": len(y),
        "PICP": float(covered.mean()), "MPIW": float((hi - lo).mean()),
        "Coverage_Gap": float(covered.mean() - (1 - settings["Alpha"])),
        "MAE": float(np.abs(y - predicted).mean()),
    }
    intervals = pd.DataFrame({
        "Configuration": settings["Configuration"], "Seed": settings["Seed"],
        "Attack": settings["Attack"], "Attack_Scale": settings["Attack_Scale"],
        "Malicious_N": settings["Malicious_N"], "CalibrationMethod": label,
        "Grade_ID": raw["grade_id"].fillna("Unknown").astype(str).to_numpy(),
        "Source": raw["source"].fillna("Unknown").astype(str).to_numpy(),
        "Steel_Family": raw["steel_family"].fillna("Unknown").astype(str).to_numpy(),
        "Actual": y, "Prediction": predicted, "Lower": lo, "Upper": hi,
        "Covered": covered.astype(int), "IntervalWidth": hi - lo
    })
    return result, intervals


def compare_existing(model, ds, features, ymean, ystd, original, tag, tol):
    original_file = original / "individual_runs" / (tag + "_intervals.csv")
    if not original_file.exists():
        raise FileNotFoundError(f"Original scenario prediction file missing: {original_file}")
    saved = pd.read_csv(original_file)
    original_pred = saved["Predicted"].to_numpy(dtype=float)
    predicted = sb.predict(model, ds["ready"]["test"], features, ymean, ystd)
    if len(saved) != len(predicted):
        raise ValueError(f"Different test lengths for {tag}")
    max_error = float(np.max(np.abs(predicted - original_pred)))
    if not np.allclose(predicted, original_pred, atol=tol, rtol=1e-6):
        raise ValueError(
            f"Reproduced model predictions mismatch original {tag}: "
            f"maximum absolute difference {max_error:.6f}. "
            "Check training parameters and original batches; do not use results.")
    return predicted, max_error


def run_scenario(cfg, ds, features, init, seed, attack, scale, bad, model_cfg,
                 original, alpha, min_group, verify_tol):
    train = ds["ready"]["train"]
    raw_y = train["target_original"].to_numpy(float)
    ymean, ystd = float(raw_y.mean()), float(raw_y.std(ddof=0))
    model = train_proposed(ds, features, init, seed, attack, scale, bad, model_cfg)
    tag = f"{cfg}_seed{seed}_{attack}_scale{scale:g}_bad{bad}_SecureFedSteel"
    predicted, max_diff = compare_existing(
        model, ds, features, ymean, ystd, original, tag, verify_tol)

    ready = ds["ready"]
    raw = ds["raw"]
    y_test = ready["test"]["target_original"].to_numpy(float)
    cal_pred = sb.predict(model, ready["calibration"], features, ymean, ystd)
    val_pred = sb.predict(model, ready["validation"], features, ymean, ystd)
    y_cal = ready["calibration"]["target_original"].to_numpy(float)
    y_val = ready["validation"]["target_original"].to_numpy(float)
    residuals_cal = np.abs(y_cal - cal_pred)
    residuals_val = np.abs(y_val - val_pred)
    q_global = exact_q(residuals_cal, alpha)
    if not np.isfinite(q_global):
        raise ValueError("Calibration partition too small for a finite 90% quantile")

    settings = {"Configuration": cfg, "Seed": seed, "Attack": attack,
                "Attack_Scale": scale, "Malicious_N": bad, "Alpha": alpha,
                "Reproduction_MaxAbsDiff": max_diff}
    radius = {"Global": np.full(len(predicted), q_global)}
    origins = {"Global": np.full(len(predicted), "global")}

    for label, col in [("SourceConditional", "source"),
                       ("FamilyConditional", "steel_family")]:
        r, src, _ = conditional_radii(
            residuals_cal, raw["calibration"][col], raw["test"][col],
            q_global, alpha, min_group)
        radius[label] = r
        origins[label] = src

    # Hierarchy: eligible family group -> eligible source group -> global.
    family = origins["FamilyConditional"] != "global"
    radius["HierarchicalFallback"] = np.where(
        family, radius["FamilyConditional"], radius["SourceConditional"])
    origins["HierarchicalFallback"] = np.where(
        family, "family", np.where(origins["SourceConditional"] != "global", "source", "global"))

    # Normalized conformal: train a difficulty estimator on VALIDATION only.
    # Input features are already transformed using TRAIN-only preprocessing.
    difficulty_model = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=8, random_state=seed, n_jobs=1)
    difficulty_model.fit(ready["validation"][features], residuals_val)
    d_val = np.maximum(difficulty_model.predict(ready["validation"][features]), 1.0)
    # Floor only from validation difficulty distribution (never from test).
    floor = max(1.0, float(np.percentile(d_val, 10)) * 0.10)
    d_cal = np.maximum(difficulty_model.predict(ready["calibration"][features]), floor)
    d_test = np.maximum(difficulty_model.predict(ready["test"][features]), floor)
    q_norm = exact_q(residuals_cal / d_cal, alpha)
    radius["Normalized"] = q_norm * d_test
    origins["Normalized"] = np.full(len(predicted), "validation_difficulty")

    metrics_rows, subgroup_rows, test_rows = [], [], []
    for method in METHODS:
        m, interval_df = evaluate_intervals(
            y_test, predicted, radius[method], method, raw["test"], settings)
        m["Fallback_N"] = int((origins[method] == "global").sum())
        m["Interval_Radius_Mean"] = float(np.mean(radius[method]))
        metrics_rows.append(m)
        # Diagnostics: group coverage, not a guarantee of per-group calibration.
        for col in ("Source", "Steel_Family"):
            for group, g in interval_df.groupby(col, dropna=False):
                subgroup_rows.append({**settings, "CalibrationMethod": method,
                                      "Dimension": col, "Group": str(group),
                                      "N": len(g), "PICP": float(g["Covered"].mean()),
                                      "MPIW": float(g["IntervalWidth"].mean()),
                                      "Small_Group": len(g) < 20})
        test_rows.append(interval_df)
    return metrics_rows, subgroup_rows, pd.concat(test_rows, ignore_index=True)


def main():
    a = arguments()
    torch.set_num_threads(2)
    paths, original = ordered_paths(a)
    datasets, features = sb.load_configs(paths)
    # Original defaults are used; no validation/test-driven hyperparameter tuning.
    model_cfg = SimpleNamespace(
        rounds=20, local_epochs=5, lr=0.003, attack_start=6,
        lambda_distance=0.8, lambda_temporal=0.4,
        clip_multiplier=2.0, min_reliability=0.10,
        max_client_weight=0.40, max_distance_score=10.0,
        max_temporal_score=2.0, server_lr=1.0,
    )
    original_config_file = original / "configuration.json"
    if original_config_file.exists():
        settings = json.loads(original_config_file.read_text(encoding="utf-8"))
        for key in vars(model_cfg):
            if key in settings and not np.isclose(float(settings[key]), float(getattr(model_cfg, key))):
                raise ValueError(f"Original batch {key}={settings[key]} differs from reproduction config")
    out = sb.batch_dir(a.out_dir)
    print("\nSECUREFEDSTEEL CALIBRATION REFINEMENT", flush=True)
    print("Original batch:", original, flush=True)
    print("New results:", out, flush=True)
    print("Methods:", ", ".join(METHODS), flush=True)
    print("No test-label tuning. Original result files are never modified.", flush=True)
    all_metrics, all_groups = [], []
    try:
        for seed in a.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            init = copy.deepcopy(sb.MLP(len(features)).state_dict())
            for cfg, ds in datasets.items():
                specs = [("none", 0.0, 0)]
                if a.quick:
                    specs += [("sign_flip", 5.0, 1), ("gaussian_noise", 5.0, 2)]
                else:
                    specs += [(attack, scale, count) for attack in a.attacks
                              for scale in a.attack_scales for count in a.malicious_counts]
                for attack, scale, n_bad in specs:
                    metrics_rows, group_rows, intervals = run_scenario(
                        cfg, ds, features, init, seed, attack, scale, n_bad,
                        model_cfg, original, a.alpha, a.min_group, a.prediction_atol)
                    all_metrics.extend(metrics_rows)
                    all_groups.extend(group_rows)
                    tag = f"{cfg}_seed{seed}_{attack}_scale{scale:g}_bad{n_bad}"
                    intervals.to_csv(out / "individual_runs" / f"{tag}_refined_intervals.csv", index=False)
                    pd.DataFrame(all_metrics).to_csv(out / "scenario_metrics.csv", index=False)
                    pd.DataFrame(all_groups).to_csv(out / "subgroup_coverage.csv", index=False)
                    print(f"{tag}: " + " | ".join(
                        f"{x['CalibrationMethod']} PICP={x['PICP']:.3f} MPIW={x['MPIW']:.1f}"
                        for x in metrics_rows), flush=True)
    finally:
        if all_metrics:
            metrics = pd.DataFrame(all_metrics)
            groups = pd.DataFrame(all_groups)
            agg = ["Configuration", "Attack", "Attack_Scale", "Malicious_N", "CalibrationMethod"]
            summary = metrics.groupby(agg, dropna=False)[["PICP", "MPIW", "Coverage_Gap", "MAE"]].agg(
                ["mean", "std"]).reset_index()
            summary.columns = ["_".join(x).rstrip("_") if isinstance(x, tuple) else x
                               for x in summary.columns]
            summary.to_csv(out / "statistical_summary.csv", index=False)
            # Paired comparison against the baseline global split conformal.
            paired = metrics.pivot_table(
                index=["Configuration", "Seed", "Attack", "Attack_Scale", "Malicious_N"],
                columns="CalibrationMethod", values=["PICP", "MPIW"], aggfunc="first")
            paired.columns = ["_".join(c) for c in paired.columns]
            paired.reset_index().to_csv(out / "paired_methods.csv", index=False)
            with pd.ExcelWriter(out / "SecureFedSteel_Calibration_Refinement.xlsx", engine="openpyxl") as w:
                metrics.to_excel(w, sheet_name="Scenario_Metrics", index=False)
                summary.to_excel(w, sheet_name="Mean_Std", index=False)
                groups.to_excel(w, sheet_name="Subgroup_Coverage", index=False)
                paired.reset_index().to_excel(w, sheet_name="Paired_Comparison", index=False)
            (out / "configuration.json").write_text(json.dumps({
                "original_batch": str(original), "config_A": str(paths["A"]),
                "config_B": str(paths["B"]), "seeds": a.seeds,
                "attacks": a.attacks, "attack_scales": a.attack_scales,
                "malicious_counts": a.malicious_counts, "quick": a.quick,
                "alpha": a.alpha, "min_group": a.min_group,
                "scenario_count": int(len(metrics) // len(METHODS)),
                "coverage_note": "No conditional/exchangeability coverage guarantee under source/grade shift",
                "training": vars(model_cfg),
                "methodology": "Validation-trained difficulty estimator; disjoint calibration residuals; test labels only for reporting",
                "privacy": "Pooled training preprocessing; not end-to-end private FL"
            }, indent=2), encoding="utf-8")
            if not summary.empty:
                clean = summary[summary["Attack"] == "none"]
                fig, ax = plt.subplots(figsize=(9, 5))
                for cfg in ("A", "B"):
                    z = clean[clean["Configuration"] == cfg]
                    if not z.empty:
                        ax.plot(z["CalibrationMethod"], z["PICP_mean"], "o-", label=f"Config {cfg}")
                ax.axhline(1 - a.alpha, color="gray", linestyle="--", label="Nominal coverage")
                ax.set_ylabel("Observed test PICP")
                ax.set_ylim(0, 1.05)
                ax.tick_params(axis="x", rotation=25)
                ax.legend()
                fig.tight_layout()
                fig.savefig(out / "clean_coverage_methods.png", dpi=220)
                plt.close(fig)
            print("\nCOMPLETE. Scenarios:", len(metrics) // len(METHODS), flush=True)
            print("RESULTS:", out / "SecureFedSteel_Calibration_Refinement.xlsx", flush=True)
            print("NOTE: failing to reach 90% is a research result; do not tune on test labels.", flush=True)


if __name__ == "__main__":
    main()
