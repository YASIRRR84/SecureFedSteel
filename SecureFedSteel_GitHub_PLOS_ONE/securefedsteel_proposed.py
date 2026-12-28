"""SecureFedSteel candidate algorithm (research prototype).

Implements a PROPOSED (not validated or proven novel) trust-bounded FL aggregator:
  robust median-centered update distances + temporal consistency + bounded
  reliability + robust-norm clipping + capped weight normalization.
Post-hoc split-conformal intervals use a disjoint calibration partition.

Run from the SecureFedSteel project folder:
    .\\.venv\\Scripts\\python.exe securefedsteel_proposed.py --quick
    .\\.venv\\Scripts\\python.exe securefedsteel_proposed.py

Data files required in ./federated_data:
  client_1.csv ... client_5.csv and global_test.csv

Limitations: clients are simulated partitions of one dataset, the server uses
pooled TRAINING-ONLY normalization (not private), and robustness/coverage are
empirical properties, NOT guarantees. Does not use Flower's runtime; locally
simulates federated rounds in PyTorch, matching the earlier experiments.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

BASE = Path(__file__).resolve().parent
FEATURES = ["NT", "QT", "TT", "C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo", "RR", "dA", "dB", "dC"]
COMPOSITION = ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]
TARGET = "Tensile"
SCENARIOS = (
    ("Clean_FedAvg", False, "fedavg"),
    ("Clean_Median", False, "median"),
    ("Clean_SecureFedSteel", False, "secure"),
    ("Poisoned_FedAvg", True, "fedavg"),
    ("Poisoned_Median", True, "median"),
    ("Poisoned_SecureFedSteel", True, "secure"),
)


def parse_args():
    p = argparse.ArgumentParser(description="SecureFedSteel proposed method and benchmark")
    p.add_argument("--quick", action="store_true", help="1 seed x 1 attack scale; smoke test")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 21, 42, 52, 62])
    p.add_argument("--attack-scales", nargs="+", type=float, default=[1, 3, 5, 7, 10])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--attack-start", type=int, default=6)
    p.add_argument("--malicious-client", type=int, default=5)
    p.add_argument("--max-client-weight", type=float, default=0.40)
    p.add_argument("--lambda-distance", type=float, default=0.8)
    p.add_argument("--lambda-temporal", type=float, default=0.4)
    p.add_argument("--min-reliability", type=float, default=0.10)
    p.add_argument("--max-distance-score", type=float, default=10.0)
    p.add_argument("--max-temporal-score", type=float, default=2.0)
    p.add_argument("--clip-multiplier", type=float, default=2.0)
    p.add_argument("--server-lr", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.10, help="Miscoverage target for split conformal intervals")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=BASE / "federated_data")
    p.add_argument("--out-dir", type=Path, default=BASE / "results" / "securefedsteel_proposed")
    a = p.parse_args()
    if a.quick:
        a.seeds, a.attack_scales = [42], [5.0]
    if not (0 < a.alpha < 1) or a.rounds < 1 or a.local_epochs < 1 or a.lr <= 0:
        p.error("alpha must be in (0,1); rounds/epochs must be positive; lr > 0")
    if a.clip_multiplier <= 0 or a.max_client_weight <= 0 or a.max_client_weight > 1:
        p.error("clip-multiplier must be positive; max-client-weight in (0,1]")
    if not (0 < a.min_reliability <= 1) or a.lambda_distance < 0 or a.lambda_temporal < 0:
        p.error("Invalid reliability parameters")
    if a.server_lr <= 0 or a.max_distance_score <= 0 or a.max_temporal_score <= 0:
        p.error("Invalid defense parameters")
    if not a.seeds or not a.attack_scales or any(s < 0 for s in a.attack_scales):
        p.error("At least one seed and nonnegative attack scale are required")
    if not (1 <= a.malicious_client <= 5):
        p.error("malicious-client must be between 1 and 5")
    if 5 * a.max_client_weight < 1 - 1e-10:
        p.error("Infeasible capped weights: max-client-weight must be >= 0.2 with 5 clients")
    return a


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SteelMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(FEATURES), 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x)


def read_data(args):
    paths = [args.data_dir / f"client_{i}.csv" for i in range(1, 6)]
    paths.append(args.data_dir / "global_test.csv")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; first run prepare_federated_data.py")
    frames = [pd.read_csv(path) for path in paths]
    for path, df in zip(paths, frames):
        if not set(FEATURES + [TARGET]).issubset(df.columns):
            raise ValueError(f"Missing features or target in {path}")
        if df.empty or not np.isfinite(df[FEATURES + [TARGET]].to_numpy(dtype=float)).all():
            raise ValueError(f"Empty or non-finite data in {path}")
    clients, test = frames[:-1], frames[-1]
    train_all = pd.concat(clients, ignore_index=True)
    # Split composition groups to prevent group overlap across train, validation,
    # calibration, and final test. Existing global_test.csv is NEVER resplit.
    group_id = pd.util.hash_pandas_object(train_all[COMPOSITION], index=False)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.split_seed)
    fitval_idx, cal_idx = next(gss.split(train_all, groups=group_id))
    fitval = train_all.iloc[fitval_idx].copy()
    cal = train_all.iloc[cal_idx].copy()
    gv = pd.util.hash_pandas_object(fitval[COMPOSITION], index=False)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.split_seed + 1)
    fit_idx, val_idx = next(gss2.split(fitval, groups=gv))
    fit = fitval.iloc[fit_idx].copy()
    val = fitval.iloc[val_idx].copy()
    # Assign fit rows back to their ORIGINAL simulated client. No mixing of
    # clients; only held-out groups are removed from the training clients.
    positions = []
    offset = 0
    for df in clients:
        positions.append(np.arange(offset, offset + len(df)))
        offset += len(df)
    fit_set = set(fit.index.tolist())
    fit_clients = [train_all.iloc[[j for j in pos if j in fit_set]].copy() for pos in positions]
    if any(len(df) == 0 for df in fit_clients):
        raise ValueError("One client has no fit records after split; change split-seed")
    # Check group disjointness for all four partitions (including original test).
    parts = [fit, val, cal, test]
    group_sets = [set(pd.util.hash_pandas_object(z[COMPOSITION], index=False)) for z in parts]
    for i in range(4):
        for j in range(i + 1, 4):
            if group_sets[i] & group_sets[j]:
                raise ValueError("Composition-group overlap detected across data partitions")
    return fit_clients, val, cal, test


def create_tensors(fit_clients, val, cal, test):
    # WARNING: pooled FIT-only scalers are used to compare against earlier
    # benchmark; they are not federated/private statistics.
    fit = pd.concat(fit_clients, ignore_index=True)
    xs = StandardScaler().fit(fit[FEATURES])
    ys = StandardScaler().fit(fit[[TARGET]])
    client_tensors = [
        (torch.tensor(xs.transform(df[FEATURES]), dtype=torch.float32),
         torch.tensor(ys.transform(df[[TARGET]]), dtype=torch.float32))
        for df in fit_clients
    ]
    def prepare(df):
        return torch.tensor(xs.transform(df[FEATURES]), dtype=torch.float32), df[TARGET].to_numpy(dtype=float)
    return client_tensors, prepare(val), prepare(cal), prepare(test), ys


def flatten_state(state):
    return torch.cat([tensor.detach().reshape(-1).float() for tensor in state.values()])


def flatten_updates(new_state, global_state):
    return flatten_state(new_state) - flatten_state(global_state)


def unflatten_update(vec, global_state):
    out, start = {}, 0
    for k, v in global_state.items():
        n = v.numel()
        out[k] = (v + vec[start:start + n].reshape(v.shape).to(v.dtype)).detach().clone()
        start += n
    if start != vec.numel():
        raise ValueError("Update dimension mismatch")
    return out


def local_train(global_state, xy, args):
    x, y = xy
    model = SteelMLP()
    model.load_state_dict(global_state)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    objective = nn.MSELoss()
    for _ in range(args.local_epochs):
        opt.zero_grad()
        loss = objective(model(x), y)
        loss.backward()
        opt.step()
    return flatten_updates(model.state_dict(), global_state)


def capped_normalize(raw, cap):
    """Normalize positive raw weights with each final weight <= cap and sum=1.

    Performs iterative proportional allocation on unsaturated indices.
    This is capped proportional normalization, NOT Euclidean projection.
    """
    w = np.asarray(raw, dtype=float)
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Expected positive finite raw weights")
    n = len(w)
    if n * cap < 1 - 1e-10:
        raise ValueError("Infeasible cap")
    out = np.zeros(n, dtype=float)
    active = np.ones(n, dtype=bool)
    remaining = 1.0
    for _ in range(n + 1):
        if not active.any():
            break
        proposed = remaining * w[active] / w[active].sum()
        over = proposed > cap + 1e-12
        if not over.any():
            out[active] = proposed
            remaining = 0
            break
        ids = np.flatnonzero(active)
        selected = ids[over]
        out[selected] = cap
        active[selected] = False
        remaining -= len(selected) * cap
        if remaining < -1e-8:
            raise ValueError("Invalid capping allocation")
    if abs(out.sum() - 1) > 1e-7 or np.any(out > cap + 1e-8):
        raise ValueError("Capped normalization failed")
    return out


def aggregate(global_state, updates, sizes, method, previous_updates, args):
    stack = torch.stack(updates)
    metadata = {"mean_reliability": np.nan, "clip_norm": np.nan,
                "max_final_weight": np.nan, "mean_distance_score": np.nan}
    if method == "fedavg":
        weights = torch.tensor(sizes, dtype=torch.float32)
        combined = (stack * (weights / weights.sum())[:, None]).sum(axis=0)
    elif method == "median":
        combined = stack.median(dim=0).values
    elif method == "secure":
        eps = 1e-8
        center = stack.median(dim=0).values
        distances = torch.linalg.vector_norm(stack - center, dim=1)
        median_distance = float(distances.median())
        distance_scores = (distances / max(median_distance, eps)).numpy()
        distance_scores = np.minimum(distance_scores, args.max_distance_score)
        temporal_scores = []
        for i, update in enumerate(updates):
            old = previous_updates[i]
            if old is None or float(torch.linalg.vector_norm(old)) < eps or float(torch.linalg.vector_norm(update)) < eps:
                temporal_scores.append(0.0)
            else:
                cosine = torch.nn.functional.cosine_similarity(update.unsqueeze(0), old.unsqueeze(0)).item()
                temporal_scores.append(min(max(0, 1 - cosine), args.max_temporal_score))
        temporal_scores = np.array(temporal_scores)
        reliability = np.exp(-args.lambda_distance * distance_scores
                             - args.lambda_temporal * temporal_scores)
        reliability = np.maximum(args.min_reliability, reliability)
        # Use the robust median client-update norm; the clip boundary is
        # independent of the magnitude of any single extreme update.
        norms = torch.linalg.vector_norm(stack, dim=1)
        clip_norm = args.clip_multiplier * max(float(norms.median()), eps)
        multipliers = (clip_norm / torch.clamp(norms, min=eps)).clamp(max=1.0)
        clipped = stack * multipliers[:, None]
        weights = capped_normalize(np.array(sizes, dtype=float) * reliability,
                                   args.max_client_weight)
        combined = (clipped * torch.tensor(weights, dtype=torch.float32)[:, None]).sum(dim=0)
        combined *= args.server_lr
        metadata = {"mean_reliability": float(reliability.mean()),
                    "clip_norm": float(clip_norm),
                    "max_final_weight": float(weights.max()),
                    "mean_distance_score": float(distance_scores.mean())}
    else:
        raise ValueError(method)
    if not torch.isfinite(combined).all():
        raise FloatingPointError("Non-finite aggregated update")
    return unflatten_update(combined, global_state), metadata


def predictions(model, evaluation_data, y_scaler):
    x, _ = evaluation_data
    model.eval()
    with torch.no_grad():
        standardized = model(x).numpy()
    return y_scaler.inverse_transform(standardized).ravel()


def scores(y_true, y_pred):
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred))}


def conformal_interval(model, cal, test, y_scaler, alpha):
    # Split conformal: use calibration only after training frozen model.
    # Marginal coverage relies on exchangeability, not assured under shift.
    cal_preds = predictions(model, cal, y_scaler)
    residuals = np.abs(cal[1] - cal_preds)
    n = len(residuals)
    k = math.ceil((n + 1) * (1 - alpha))
    q = float(np.sort(residuals)[k - 1]) if k <= n else float("inf")
    test_preds = predictions(model, test, y_scaler)
    lower, upper = test_preds - q, test_preds + q
    coverage = float(np.mean((test[1] >= lower) & (test[1] <= upper)))
    return {"Calibration_N": n, "Conformal_Quantile": q,
            "PICP": coverage, "MPIW": float(np.mean(upper - lower)),
            "Alpha": alpha}, pd.DataFrame({"Actual": test[1], "Predicted": test_preds,
                                            "Lower": lower, "Upper": upper})


def run_one(seed, scale, name, attacked, method, initial_state, fit_clients,
            val, cal, test, y_scaler, args, individual_dir):
    # Paired scenarios use exactly the same initial weights for a given seed.
    model = SteelMLP()
    model.load_state_dict(copy.deepcopy(initial_state))
    sizes = [len(xy[0]) for xy in fit_clients]
    previous_updates = [None] * len(fit_clients)
    history = []
    for rnd in range(1, args.rounds + 1):
        global_state = copy.deepcopy(model.state_dict())
        updates = []
        for cid, xy in enumerate(fit_clients, start=1):
            delta = local_train(global_state, xy, args)
            if attacked and cid == args.malicious_client and rnd >= args.attack_start:
                delta = -float(scale) * delta  # attack: sign-flip and scale update
            updates.append(delta)
        new_state, meta = aggregate(global_state, updates, sizes, method,
                                    previous_updates, args)
        model.load_state_dict(new_state)
        previous_updates = [u.detach().clone() for u in updates]
        # Validate every round (but do not tune using final test).
        val_score = scores(val[1], predictions(model, val, y_scaler))
        history.append({"Seed": seed, "Attack_Scale": scale, "Scenario": name,
                        "Round": rnd, "Val_MAE": val_score["MAE"],
                        "Val_RMSE": val_score["RMSE"], "Val_R2": val_score["R2"], **meta})
    test_score = scores(test[1], predictions(model, test, y_scaler))
    unc, interval_frame = conformal_interval(model, cal, test, y_scaler, args.alpha)
    result = {"Seed": seed, "Attack_Scale": scale, "Scenario": name,
              "Train_N": sum(sizes), "Validation_N": len(val[1]),
              "Test_N": len(test[1]), **test_score, **unc,
              "Final_Val_MAE": history[-1]["Val_MAE"]}
    tag = f"seed_{seed}_scale_{scale:g}_{name}"
    pd.DataFrame(history).to_csv(individual_dir / f"{tag}_rounds.csv", index=False)
    interval_frame.to_csv(individual_dir / f"{tag}_intervals.csv", index=False)
    return result, history


def main():
    args = parse_args()
    torch.set_num_threads(2)
    fit_frames, val, cal, test = read_data(args)
    fit_clients, val, cal, test, ys = create_tensors(fit_frames, val, cal, test)
    print("SECUREFEDSTEEL — CANDIDATE METHOD, NOT YET VALIDATED")
    print("Fit clients:", [len(d[0]) for d in fit_clients],
          "Validation:", len(val[1]), "Calibration:", len(cal[1]), "Test:", len(test[1]))
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    batch = root / stem
    suffix = 1
    while batch.exists():
        batch = root / f"{stem}_{suffix}"
        suffix += 1
    batch.mkdir(parents=True)
    individual = batch / "individual_runs"
    individual.mkdir()
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    settings.update({"fit_client_sizes": [len(d[0]) for d in fit_clients],
                     "validation_size": len(val[1]), "calibration_size": len(cal[1]),
                     "test_size": len(test[1]),
                     "data_policy": "Composition-group disjoint. Pooled fit-only scalers (not private).",
                     "method_status": "Candidate research algorithm, NOT proven novel or secure"})
    (batch / "configuration.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    all_final, all_rounds = [], []
    for seed in args.seeds:
        seed_everything(seed)
        initial = copy.deepcopy(SteelMLP().state_dict())
        for scale in args.attack_scales:
            for name, attack, method in SCENARIOS:
                result, history = run_one(seed, scale, name, attack, method,
                                          initial, fit_clients, val, cal, test, ys, args, individual)
                all_final.append(result)
                all_rounds.extend(history)
                # Progressive crash-safe saving after every scenario.
                pd.DataFrame(all_final).to_csv(batch / "final_results.csv", index=False)
                pd.DataFrame(all_rounds).to_csv(batch / "validation_rounds.csv", index=False)
                print(f"seed={seed:>2} attack={scale:>4g} {name:<25} "
                      f"test MAE={result['MAE']:.3f} RMSE={result['RMSE']:.3f} "
                      f"R2={result['R2']:.3f} PICP={result['PICP']:.3f}", flush=True)
    finals = pd.DataFrame(all_final)
    rounds = pd.DataFrame(all_rounds)
    stats = finals.groupby(["Attack_Scale", "Scenario"], sort=True)[["MAE", "RMSE", "R2", "PICP", "MPIW"]].agg(["mean", "std"])
    stats.columns = [f"{metric}_{aggregation}" for metric, aggregation in stats.columns]
    stats = stats.reset_index()
    stats.to_csv(batch / "statistical_summary.csv", index=False)
    paired = finals.pivot(index=["Seed", "Attack_Scale"], columns="Scenario", values="MAE").reset_index()
    paired["Defense_Reduction_vs_Poisoned_FedAvg_Percent"] = 100 * (
        paired["Poisoned_FedAvg"] - paired["Poisoned_SecureFedSteel"]
    ) / paired["Poisoned_FedAvg"].replace(0, np.nan)
    paired.to_csv(batch / "paired_defense_comparison.csv", index=False)
    with pd.ExcelWriter(batch / "SecureFedSteel_Proposed_Results.xlsx", engine="openpyxl") as writer:
        finals.to_excel(writer, sheet_name="Final_Test_Results", index=False)
        stats.to_excel(writer, sheet_name="Mean_Std", index=False)
        paired.to_excel(writer, sheet_name="Paired_Defense", index=False)
        rounds.to_excel(writer, sheet_name="Validation_Rounds", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in ["Poisoned_FedAvg", "Poisoned_Median", "Poisoned_SecureFedSteel"]:
        d = stats.loc[stats.Scenario == name].sort_values("Attack_Scale")
        ax.errorbar(d.Attack_Scale, d.MAE_mean, yerr=d.MAE_std.fillna(0), capsize=3,
                    marker="o", label=name.replace("_", " "))
    ax.set(title="Poisoned aggregation: MAE across seeds", xlabel="Attack amplification factor",
           ylabel="Final-round test MAE (mean ± SD)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(batch / "poisoned_methods_mae.png", dpi=240)
    plt.close(fig)
    print("\nFINAL MEAN AND SD:\n", stats.to_string(index=False))
    print("\nSaved results:", batch.resolve())
    print("Reminder: comparisons are on NEW fit/validation/calibration splits;")
    print("do not compare their metrics directly against the earlier 288-row training results.")


if __name__ == "__main__":
    main()
