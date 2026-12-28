"""SecureFedSteel ablation and robust-baseline evaluation.

Place next to securefedsteel_proposed.py; run from VS Code:
    .\\.venv\\Scripts\\python.exe securefedsteel_ablation.py --quick
    .\\.venv\\Scripts\\python.exe securefedsteel_ablation.py

Uses the SAME composition-group-disjoint data splitting and scaling as the
original proposed research prototype. This is a local FL simulation, NOT a
privacy-preserving FL deployment. Does not demonstrate a novel guarantee.

Comparison: FedAvg, coordinate-wise Median, 20% TrimmedMean, full proposed,
and variants without distance reliability, temporal reliability, reliability
weights entirely, or update clipping. Both clean and attacked conditions.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import securefedsteel_proposed as original

BASE = Path(__file__).resolve().parent
METHODS = (
    "FedAvg", "Median", "TrimmedMean",
    "SecureFedSteel_Full", "No_Distance", "No_Temporal",
    "No_Reliability", "No_Clipping",
)


def arguments():
    p = argparse.ArgumentParser(description="Paired SecureFedSteel ablation and baselines")
    p.add_argument("--quick", action="store_true", help="one seed, one attack strength")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 21, 42, 52, 62])
    p.add_argument("--attack-scales", nargs="+", type=float, default=[1, 3, 5, 7, 10])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--attack-start", type=int, default=6)
    p.add_argument("--malicious-client", type=int, default=5)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--max-client-weight", type=float, default=0.4)
    p.add_argument("--lambda-distance", type=float, default=0.8)
    p.add_argument("--lambda-temporal", type=float, default=0.4)
    p.add_argument("--min-reliability", type=float, default=0.1)
    p.add_argument("--max-distance-score", type=float, default=10.0)
    p.add_argument("--max-temporal-score", type=float, default=2.0)
    p.add_argument("--clip-multiplier", type=float, default=2.0)
    p.add_argument("--server-lr", type=float, default=1.0)
    p.add_argument("--data-dir", type=Path, default=BASE / "federated_data")
    p.add_argument("--out-dir", type=Path, default=BASE / "results" / "securefedsteel_ablation")
    a = p.parse_args()
    if a.quick:
        a.seeds = [42]
        a.attack_scales = [5.0]
    if (not a.seeds or not a.attack_scales or any(s < 0 for s in a.attack_scales)
        or a.rounds <= 0 or a.local_epochs <= 0 or a.lr <= 0
        or a.attack_start < 1 or a.clip_multiplier <= 0
        or a.max_client_weight < 0.2 or a.max_client_weight > 1
        or not (0 < a.alpha < 1) or not (0 < a.min_reliability <= 1)
        or a.lambda_distance < 0 or a.lambda_temporal < 0
        or a.max_distance_score <= 0 or a.max_temporal_score <= 0
        or a.server_lr <= 0 or not (1 <= a.malicious_client <= 5)):
        p.error("Invalid experiment parameters")
    return a


def mean_metadata():
    return {"mean_reliability": float("nan"), "clip_norm": float("nan"),
            "max_final_weight": float("nan"), "mean_distance_score": float("nan")}


def aggregate(global_state, updates, sizes, method, previous, args):
    """Single server aggregation step; ablations are exact components of full method."""
    stack = torch.stack(updates)
    n = len(updates)
    if method == "FedAvg":
        weights = torch.tensor(sizes, dtype=torch.float32)
        combined = (stack * (weights / weights.sum())[:, None]).sum(dim=0)
        meta = mean_metadata()
    elif method == "Median":
        combined = stack.median(dim=0).values
        meta = mean_metadata()
    elif method == "TrimmedMean":
        # 5 clients: trim the lowest and highest value per coordinate (20% each).
        trim = int(math.floor(0.2 * n))
        if 2 * trim >= n:
            raise ValueError("Too few clients for requested trimmed mean")
        combined = stack.sort(dim=0).values[trim:n - trim].mean(dim=0)
        meta = mean_metadata()
    elif method in METHODS[3:]:
        eps = 1e-8
        center = stack.median(dim=0).values
        distances = torch.linalg.vector_norm(stack - center, dim=1)
        middle = float(distances.median())
        ds = (distances / max(middle, eps)).detach().cpu().numpy()
        ds = np.minimum(ds, args.max_distance_score)
        ts = []
        for u, old in zip(updates, previous):
            if old is None or float(torch.linalg.vector_norm(old)) < eps or float(torch.linalg.vector_norm(u)) < eps:
                ts.append(0.0)
            else:
                cosine = torch.nn.functional.cosine_similarity(u[None, :], old[None, :]).item()
                ts.append(min(max(0.0, 1.0 - cosine), args.max_temporal_score))
        ts = np.asarray(ts, dtype=float)
        lam_d = 0.0 if method in ("No_Distance", "No_Reliability") else args.lambda_distance
        lam_t = 0.0 if method in ("No_Temporal", "No_Reliability") else args.lambda_temporal
        reliability = np.maximum(args.min_reliability, np.exp(-lam_d * ds - lam_t * ts))

        norms = torch.linalg.vector_norm(stack, dim=1)
        cutoff = args.clip_multiplier * max(float(norms.median()), eps)
        if method == "No_Clipping":
            clipped = stack
        else:
            factors = (cutoff / torch.clamp(norms, min=eps)).clamp(max=1.0)
            clipped = stack * factors[:, None]
        weights = original.capped_normalize(np.asarray(sizes, dtype=float) * reliability,
                                            args.max_client_weight)
        combined = (clipped * torch.tensor(weights, dtype=torch.float32)[:, None]).sum(dim=0)
        combined *= args.server_lr
        meta = {"mean_reliability": float(reliability.mean()),
                "clip_norm": float(cutoff) if method != "No_Clipping" else float("nan"),
                "max_final_weight": float(weights.max()),
                "mean_distance_score": float(ds.mean())}
    else:
        raise ValueError(method)
    if not torch.isfinite(combined).all():
        raise FloatingPointError(f"Non-finite aggregation: {method}")
    return original.unflatten_update(combined, global_state), meta


def experiment(seed, strength, condition, method, state, client_data,
               val, cal, test, y_scaler, a, folder):
    model = original.SteelMLP()
    model.load_state_dict(copy.deepcopy(state))
    prev = [None] * len(client_data)
    sizes = [len(x) for x, _ in client_data]
    history = []
    for rnd in range(1, a.rounds + 1):
        state_now = copy.deepcopy(model.state_dict())
        updates = []
        for cid, tensors in enumerate(client_data, start=1):
            update = original.local_train(state_now, tensors, a)
            if condition == "Poisoned" and cid == a.malicious_client and rnd >= a.attack_start:
                update = -float(strength) * update
            updates.append(update)
        new_state, meta = aggregate(state_now, updates, sizes, method, prev, a)
        model.load_state_dict(new_state)
        prev = [u.detach().clone() for u in updates]
        # Only validation data are evaluated per round. No test-based tuning.
        v = original.scores(val[1], original.predictions(model, val, y_scaler))
        history.append({"Seed": seed, "Attack_Scale": strength,
                        "Condition": condition, "Method": method, "Round": rnd,
                        "Val_MAE": v["MAE"], "Val_RMSE": v["RMSE"], "Val_R2": v["R2"], **meta})
    preds = original.predictions(model, test, y_scaler)
    metrics = original.scores(test[1], preds)
    unc, intervals = original.conformal_interval(model, cal, test, y_scaler, a.alpha)
    final = {"Seed": seed, "Attack_Scale": strength, "Condition": condition,
             "Method": method, "Train_N": sum(sizes), "Validation_N": len(val[1]),
             "Calibration_N": len(cal[1]), "Test_N": len(test[1]),
             **metrics, **unc, "Final_Val_MAE": history[-1]["Val_MAE"]}
    tag = f"seed_{seed}_scale_{strength:g}_{condition}_{method}"
    pd.DataFrame(history).to_csv(folder / f"{tag}_rounds.csv", index=False)
    intervals.to_csv(folder / f"{tag}_intervals.csv", index=False)
    return final, history


def save_summary(batch, finals, rounds):
    f = pd.DataFrame(finals)
    if f.empty:
        return
    f.to_csv(batch / "final_results.csv", index=False)
    pd.DataFrame(rounds).to_csv(batch / "validation_rounds.csv", index=False)


def finish_reports(batch, finals, rounds, a):
    df = pd.DataFrame(finals)
    hist = pd.DataFrame(rounds)
    metrics = ["MAE", "RMSE", "R2", "PICP", "MPIW"]
    stats = df.groupby(["Attack_Scale", "Condition", "Method"])[metrics].agg(["mean", "std"])
    stats.columns = [f"{metric}_{agg}" for metric, agg in stats.columns]
    stats = stats.reset_index()
    stats.to_csv(batch / "statistical_summary.csv", index=False)

    # Same seed, scale and attack condition for each comparison.
    paired = df.pivot(index=["Seed", "Attack_Scale", "Condition"],
                      columns="Method", values="MAE").reset_index()
    paired["Full_minus_Median_MAE"] = paired["SecureFedSteel_Full"] - paired["Median"]
    paired["Full_minus_TrimmedMean_MAE"] = paired["SecureFedSteel_Full"] - paired["TrimmedMean"]
    paired["Full_vs_Median_Reduction_Percent"] = 100 * (
        paired["Median"] - paired["SecureFedSteel_Full"]) / paired["Median"].replace(0, np.nan)
    paired.to_csv(batch / "paired_comparison.csv", index=False)

    # Clean-condition penalty for each seed/scale, paired with the identical
    # attacked condition. Replicated clean rows across scales are NOT
    # independent observations.
    paired_wide = df.pivot(index=["Seed", "Attack_Scale", "Method"],
                           columns="Condition", values="MAE").reset_index()
    paired_wide["Attack_MAE_Increase"] = paired_wide["Poisoned"] - paired_wide["Clean"]
    paired_wide.to_csv(batch / "clean_vs_poisoned.csv", index=False)

    with pd.ExcelWriter(batch / "SecureFedSteel_Ablation_Results.xlsx", engine="openpyxl") as writer:
        for name, frame in [("Final_Test", df), ("Mean_Std", stats),
                            ("Paired_Methods", paired), ("Clean_vs_Attack", paired_wide),
                            ("Validation_Rounds", hist)]:
            frame.to_excel(writer, sheet_name=name, index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    for method in METHODS:
        part = stats[(stats.Condition == "Poisoned") & (stats.Method == method)].sort_values("Attack_Scale")
        ax.errorbar(part.Attack_Scale, part.MAE_mean,
                    yerr=part.MAE_std.fillna(0), marker="o", capsize=2, label=method)
    ax.set_xlabel("Attack amplification factor")
    ax.set_ylabel("Final test MAE (mean ± SD across seeds)")
    ax.set_title("SecureFedSteel: robust baselines and component ablations")
    ax.set_yscale("symlog", linthresh=50)  # allows robust methods to remain visible
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(batch / "ablation_mae.png", dpi=240)
    plt.close(fig)

    # Separate zoom for robust methods; no misleading compression by FedAvg.
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in METHODS[1:]:
        part = stats[(stats.Condition == "Poisoned") & (stats.Method == method)].sort_values("Attack_Scale")
        ax.plot(part.Attack_Scale, part.MAE_mean, marker="o", label=method)
    ax.set(xlabel="Attack amplification factor", ylabel="Mean final test MAE",
           title="Robust aggregation ablation (excluding attacked FedAvg)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(batch / "ablation_robust_zoom.png", dpi=240)
    plt.close(fig)

    print("\nPOISONED FINAL TEST MAE — MEAN ± SD BY ATTACK STRENGTH")
    print(stats[stats.Condition == "Poisoned"][["Attack_Scale", "Method", "MAE_mean", "MAE_std", "PICP_mean"]].to_string(index=False))
    print("\nSaved results:", batch.resolve())
    print("Research caveats: fixed composition partitions; pooled training-only scalers; repeated")
    print("test measurements across seeds/scales are correlated. Proposed method is not validated as novel.")


def main():
    a = arguments()
    torch.set_num_threads(2)
    fit_frames, val, cal, test = original.read_data(a)
    train, val, cal, test, y_scaler = original.create_tensors(fit_frames, val, cal, test)
    root = a.out_dir
    root.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    batch = root / name
    suffix = 1
    while batch.exists():
        batch = root / f"{name}_{suffix}"
        suffix += 1
    batch.mkdir(parents=True)
    each = batch / "individual_runs"
    each.mkdir()
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    settings.update({"methods": METHODS, "fit_client_sizes": [len(t[0]) for t in train],
                     "validation_size": len(val[1]), "calibration_size": len(cal[1]),
                     "test_size": len(test[1]),
                     "normalization": "Pooled FIT-only statistics; not privacy preserving",
                     "partition": "Same GroupShuffleSplit protocol as securefedsteel_proposed.py",
                     "clean_scale_repeats": "Clean results are repeated across attack scales; not independent",
                     "status": "Experimental proposed method, not proven novel"})
    (batch / "configuration.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print("SECUREFEDSTEEL ABLATION AND ROBUST BASELINES", flush=True)
    print("Fit clients:", [len(t[0]) for t in train], "Validation:", len(val[1]),
          "Calibration:", len(cal[1]), "Test:", len(test[1]), flush=True)
    total = len(a.seeds) * len(a.attack_scales) * len(METHODS) * 2
    print(f"Scenario runs: {total}. Output folder: {batch}", flush=True)
    finals, all_rounds = [], []
    completed = 0
    try:
        for seed in a.seeds:
            original.seed_everything(seed)
            init_state = copy.deepcopy(original.SteelMLP().state_dict())
            for scale in a.attack_scales:
                for condition in ("Clean", "Poisoned"):
                    for method in METHODS:
                        final, history = experiment(seed, scale, condition, method,
                                                    init_state, train, val, cal, test,
                                                    y_scaler, a, each)
                        finals.append(final)
                        all_rounds.extend(history)
                        save_summary(batch, finals, all_rounds)
                        completed += 1
                        print(f"[{completed:>3}/{total}] seed={seed} scale={scale:g} {condition:<8} "
                              f"{method:<20} MAE={final['MAE']:.3f} "
                              f"PICP={final['PICP']:.3f}", flush=True)
    except Exception:
        print(f"Interrupted; completed runs saved in: {batch}", flush=True)
        raise
    finish_reports(batch, finals, all_rounds, a)


if __name__ == "__main__":
    main()
