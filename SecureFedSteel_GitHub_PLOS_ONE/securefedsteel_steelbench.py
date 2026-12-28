"""SecureFedSteel independent SteelBench evaluation: client Configurations A and B.

Copy this file beside securefedsteel_proposed.py in the SecureFedSteel project.

Quick check (16 runs):
    .\\.venv\\Scripts\\python.exe -u securefedsteel_steelbench.py --quick

Full multi-attack study (520 runs, 20 rounds each):
    .\\.venv\\Scripts\\python.exe -u securefedsteel_steelbench.py

Requirements: torch, pandas, numpy, scikit-learn, matplotlib, openpyxl.
NOTE: pooled training-only preprocessor is reused from preparation; THIS IS NOT
fully private federated normalization, nor a real multi-plant deployment.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn

# Reuse the EXACT previously evaluated candidate SecureFedSteel aggregator.
from securefedsteel_proposed import aggregate as proposed_aggregate

BASE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "calibration", "test")
METHODS = ("FedAvg", "Median", "TrimmedMean", "SecureFedSteel")
ATTACKS = ("sign_flip", "model_replacement", "gaussian_noise")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="16-run smoke test")
    p.add_argument("--a-batch", type=Path, default=None,
                   help="Configuration A preparation batch directory")
    p.add_argument("--b-batch", type=Path, default=None,
                   help="Configuration B preparation batch directory")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--attack-start", type=int, default=6)
    p.add_argument("--attack-scales", type=float, nargs="+", default=[5.0, 10.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 21, 42, 52, 62])
    p.add_argument("--malicious-counts", type=int, nargs="+", default=[1, 2])
    p.add_argument("--malicious-policy", choices=["last", "largest"], default="last")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--clip-multiplier", type=float, default=2.0)
    p.add_argument("--lambda-distance", type=float, default=0.8)
    p.add_argument("--lambda-temporal", type=float, default=0.4)
    p.add_argument("--min-reliability", type=float, default=0.10)
    p.add_argument("--max-client-weight", type=float, default=0.40)
    p.add_argument("--max-distance-score", type=float, default=10.0)
    p.add_argument("--max-temporal-score", type=float, default=2.0)
    p.add_argument("--server-lr", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path,
                   default=BASE / "results" / "securefedsteel_steelbench")
    a = p.parse_args()
    if a.quick:
        a.seeds = [42]
        a.attack_scales = [5.0]
        a.malicious_counts = [1]
        a.rounds = 3
        a.local_epochs = 2
        a.attack_start = 2
    if a.rounds < 1 or a.local_epochs < 1 or a.lr <= 0:
        p.error("rounds, local-epochs and lr must be positive")
    if not 0 < a.alpha < 1 or not 0.2 <= a.max_client_weight <= 1:
        p.error("alpha must be (0,1) and max-client-weight >= 0.2")
    if any(x < 0 for x in a.attack_scales) or any(x not in (1, 2) for x in a.malicious_counts):
        p.error("attack scales must be nonnegative; malicious counts must be 1 or 2")
    return a


def discover_batch(root, pattern):
    matches = sorted([p for p in root.glob(pattern) if p.is_dir()],
                     key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"Could not locate {pattern} under {root}. Use --a-batch/--b-batch.")
    return matches[0]


def setup_paths(a):
    root = BASE / "steelbench_federated"
    a_dir = a.a_batch or discover_batch(root, "batch_*")
    b_dir = a.b_batch or discover_batch(root, "configuration_B_balanced_*")
    for name, path in (("A", a_dir), ("B", b_dir)):
        for part in SPLITS:
            for kind in ("raw_partitions", "model_ready"):
                f = path / kind / f"{part}.csv"
                if not f.is_file():
                    raise FileNotFoundError(f"Configuration {name} is missing {f}")
        for client in range(1, 6):
            for kind in ("raw_partitions", "model_ready"):
                f = path / kind / f"client_{client}.csv"
                if not f.is_file():
                    raise FileNotFoundError(f"Configuration {name} is missing {f}")
        if not (path / "configuration.json").is_file():
            raise FileNotFoundError(f"Missing configuration.json in {path}")
    return {"A": a_dir, "B": b_dir}


def data_hash(frame):
    """Multiset fingerprint; order-insensitive with repeated rows counted."""
    rows = pd.util.hash_pandas_object(frame.reset_index(drop=True), index=False).to_numpy()
    return hashlib.sha256(np.sort(rows).tobytes()).hexdigest()


def load_configs(paths):
    datasets = {}
    for key, directory in paths.items():
        raw = {s: pd.read_csv(directory / "raw_partitions" / f"{s}.csv") for s in SPLITS}
        ready = {s: pd.read_csv(directory / "model_ready" / f"{s}.csv") for s in SPLITS}
        raw_clients = [pd.read_csv(directory / "raw_partitions" / f"client_{i}.csv") for i in range(1, 6)]
        clients = [pd.read_csv(directory / "model_ready" / f"client_{i}.csv") for i in range(1, 6)]
        config = json.loads((directory / "configuration.json").read_text(encoding="utf-8"))
        group = config.get("group_key", "grade_id")
        if group not in raw["train"].columns:
            raise ValueError(f"Missing {group} in {key} raw train")
        for split in SPLITS:
            if len(raw[split]) != len(ready[split]):
                raise ValueError(f"{key} {split}: raw and transformed row counts differ")
        sets = {}
        for split in SPLITS:
            if raw[split][group].isna().any():
                raise ValueError(f"{key} {split}: null group ID; cannot audit disjointness")
            sets[split] = set(raw[split][group].astype(str))
        for x in SPLITS:
            for y in SPLITS:
                if x < y and not sets[x].isdisjoint(sets[y]):
                    raise ValueError(f"{key}: grade leakage between {x} and {y}")
        client_sets = [set(df[group].astype(str)) for df in raw_clients]
        if any(not groups for groups in client_sets):
            raise ValueError(f"{key}: empty client")
        if set.union(*client_sets) != sets["train"] or sum(map(len, client_sets)) != len(sets["train"]):
            raise ValueError(f"{key}: client groups overlap or do not cover train groups")
        if sum(map(len, clients)) != len(ready["train"]):
            raise ValueError(f"{key}: client row count mismatch")
        if data_hash(pd.concat(clients, ignore_index=True)) != data_hash(ready["train"]):
            raise ValueError(f"{key}: prepared client rows are not identical to prepared training rows")
        if not all(list(df.columns) == list(ready["train"].columns) for df in clients):
            raise ValueError(f"{key}: different encoded feature columns across clients")
        datasets[key] = {"raw": raw, "ready": ready, "clients": clients,
                         "group": group, "source": directory}
    # A/B MUST share identical trained preprocessing and evaluation sets.
    for split in SPLITS:
        if data_hash(datasets["A"]["raw"][split]) != data_hash(datasets["B"]["raw"][split]):
            raise ValueError(f"A/B raw {split} differs; refusing unfair comparison")
        if data_hash(datasets["A"]["ready"][split]) != data_hash(datasets["B"]["ready"][split]):
            raise ValueError(f"A/B encoded {split} differs; preprocessing not identical")
    train_cols = list(datasets["A"]["ready"]["train"].columns)
    if not {"target_original", "tensile_strength"}.issubset(train_cols):
        raise ValueError("Expected target_original and tensile_strength in model_ready CSV")
    features = [c for c in train_cols if c not in ("target_original", "tensile_strength")]
    if not features:
        raise ValueError("No encoded input features")
    for key, ds in datasets.items():
        for split, frame in list(ds["ready"].items()) + [(f"client_{i+1}", f) for i, f in enumerate(ds["clients"])]:
            if not np.isfinite(frame[features + ["tensile_strength", "target_original"]].to_numpy(float)).all():
                raise ValueError(f"Nonfinite features/targets for {key} {split}")
            if (frame["target_original"].abs() > 1e8).any():
                raise ValueError(f"Check target units: {key} {split}")
    print("Verified grade-disjoint splits and identical A/B evaluation records.")
    print("Encoded input features:", len(features))
    for key, ds in datasets.items():
        print(f"Configuration {key}: clients={[len(x) for x in ds['clients']]}"
              f" | val={len(ds['ready']['validation'])} cal={len(ds['ready']['calibration'])}"
              f" test={len(ds['ready']['test'])}")
    return datasets, features


class MLP(nn.Module):
    def __init__(self, nfeatures):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nfeatures, 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x)


def tensor_features(df, features):
    return (torch.tensor(df[features].to_numpy(dtype=np.float32)),
            torch.tensor(df["tensile_strength"].to_numpy(dtype=np.float32)).reshape(-1, 1))


def flatten_state(state):
    return torch.cat([v.detach().float().reshape(-1) for v in state.values()])


def train_local(global_state, xy, nfeatures, a):
    model = MLP(nfeatures)
    model.load_state_dict(global_state)
    optim = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(a.local_epochs):
        optim.zero_grad()
        loss = loss_fn(model(xy[0]), xy[1])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite local training loss")
        loss.backward()
        optim.step()
    state = model.state_dict()
    return flatten_state(state) - flatten_state(global_state)


def state_with_delta(state, delta):
    new = {}
    cursor = 0
    for k, v in state.items():
        size = v.numel()
        new[k] = (v + delta[cursor:cursor+size].reshape(v.shape)).detach().clone()
        cursor += size
    return new


def trimmed_mean(updates):
    stack = torch.stack(updates)
    # With five clients, trim one extreme at each coordinate (20% each tail).
    if len(updates) != 5:
        raise ValueError("This trimmed mean baseline requires exactly 5 clients")
    return stack.sort(dim=0).values[1:-1].mean(dim=0)


def poison(delta, name, scale, rng, reference_norm):
    """Match the attack families used by securefedsteel_multiattack.py.

    reference_norm is the median honest-update L2 norm, an ORACLE attack
    strength reference used only in simulation (not a realistic adversary API).
    The strengths of different families are not directly comparable.
    """
    eps = 1e-12
    norm = max(float(reference_norm), eps)
    if name == "sign_flip":
        return -float(scale) * delta
    if name == "model_replacement":
        return -float(scale) * norm * delta / torch.linalg.vector_norm(delta).clamp_min(eps)
    if name == "gaussian_noise":
        noise = torch.tensor(rng.normal(0, 1, size=len(delta)), dtype=delta.dtype)
        noise /= torch.linalg.vector_norm(noise).clamp_min(eps)
        return delta + float(scale) * norm * noise
    raise ValueError(f"Unknown attack: {name}")


def metrics(actual, pred):
    return {"MAE": float(mean_absolute_error(actual, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
            "R2": float(r2_score(actual, pred))}


def predict(model, df, features, y_mean, y_std):
    model.eval()
    with torch.no_grad():
        X = torch.tensor(df[features].to_numpy(dtype=np.float32))
        pred_scaled = model(X).numpy().reshape(-1)
    return pred_scaled * y_std + y_mean


def evaluate(model, df, features, y_mean, y_std):
    return metrics(df["target_original"].to_numpy(float),
                   predict(model, df, features, y_mean, y_std))


def conformal(model, cal, test, features, mean, std, alpha):
    actual_cal = cal["target_original"].to_numpy(float)
    cal_error = np.abs(actual_cal - predict(model, cal, features, mean, std))
    n = len(cal_error)
    k = math.ceil((n + 1) * (1 - alpha))
    q = float(np.sort(cal_error)[k - 1]) if k <= n else float("inf")
    actual = test["target_original"].to_numpy(float)
    predicted = predict(model, test, features, mean, std)
    lower, upper = predicted - q, predicted + q
    return ({"PICP": float(np.mean((actual >= lower) & (actual <= upper))),
             "MPIW": float(np.mean(upper - lower)), "Conformal_Quantile": q,
             "Calibration_N": n},
            pd.DataFrame({"Actual": actual, "Predicted": predicted,
                          "Lower": lower, "Upper": upper}))


def execute(ds, features, init_state, seed, method, attack, strength,
            n_bad, a, out_path, y_mean, y_std):
    model = MLP(len(features))
    model.load_state_dict(copy.deepcopy(init_state))
    clients = [tensor_features(df, features) for df in ds["clients"]]
    sizes = [len(x[0]) for x in clients]
    if a.malicious_policy == "last":
        bad = list(range(5 - n_bad, 5))
    else:
        bad = np.argsort(sizes)[-n_bad:].tolist()
    previous = [None] * 5
    val = ds["ready"]["validation"]
    rows = []
    # Independent attack random stream per scenario, shared across aggregation methods.
    attack_seed = seed * 100000 + int(strength * 100) * 10 + n_bad + sum(map(ord, attack))
    rng = np.random.default_rng(attack_seed)
    for rnd in range(1, a.rounds + 1):
        current = copy.deepcopy(model.state_dict())
        honest_updates = [train_local(current, xy, len(features), a) for xy in clients]
        honest_indices = [idx for idx in range(5) if idx not in bad]
        reference_norm = float(torch.stack([
            torch.linalg.vector_norm(honest_updates[idx]) for idx in honest_indices
        ]).median())
        updates = []
        for idx, local in enumerate(honest_updates):
            if attack != "none" and rnd >= a.attack_start and idx in bad:
                local = poison(local, attack, strength, rng, reference_norm)
            updates.append(local)
        if method == "TrimmedMean":
            updated = state_with_delta(current, trimmed_mean(updates))
            meta = {}
        else:
            mapped = {"FedAvg": "fedavg", "Median": "median", "SecureFedSteel": "secure"}
            updated, meta = proposed_aggregate(
                current, updates, sizes, mapped[method], previous, a)
        model.load_state_dict(updated)
        previous = [delta.detach().clone() for delta in updates]
        val_m = evaluate(model, val, features, y_mean, y_std)
        rows.append({"Round": rnd, **{f"Val_{k}": v for k, v in val_m.items()}, **meta})
    test = ds["ready"]["test"]
    score = evaluate(model, test, features, y_mean, y_std)
    unc, interval = conformal(model, ds["ready"]["calibration"], test,
                              features, y_mean, y_std, a.alpha)
    pd.DataFrame(rows).to_csv(out_path.with_name(out_path.stem + "_rounds.csv"), index=False)
    interval.to_csv(out_path.with_name(out_path.stem + "_intervals.csv"), index=False)
    return {**score, **unc, "Final_Val_MAE": rows[-1]["Val_MAE"],
            "Train_N": sum(sizes), "Validation_N": len(val),
            "Test_N": len(test), "Malicious_Client_Ids": ";".join(str(i+1) for i in bad)}, rows


def batch_dir(out_root):
    out_root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    path = out_root / stem
    increment = 1
    while path.exists():
        path = out_root / f"{stem}_{increment}"
        increment += 1
    path.mkdir()
    (path / "individual_runs").mkdir()
    return path


def write_reports(batch, finals, rounds):
    f = pd.DataFrame(finals)
    r = pd.DataFrame(rounds)
    f.to_csv(batch / "final_results.csv", index=False)
    r.to_csv(batch / "validation_rounds.csv", index=False)
    if f.empty:
        return
    metrics_keys = ["MAE", "RMSE", "R2", "PICP", "MPIW"]
    grouped = (f.groupby(["Configuration", "Attack", "Attack_Scale", "Malicious_N", "Method"],
                         dropna=False)[metrics_keys].agg(["mean", "std"]))
    grouped.columns = [f"{m}_{stat}" for m, stat in grouped.columns]
    summary = grouped.reset_index()
    summary.to_csv(batch / "statistical_summary.csv", index=False)
    attacked = f[f["Attack"] != "none"]
    pairs = attacked.pivot_table(index=["Configuration", "Seed", "Attack", "Attack_Scale", "Malicious_N"],
                                 columns="Method", values="MAE", aggfunc="first").reset_index()
    if {"Median", "SecureFedSteel"}.issubset(pairs.columns):
        pairs["Secure_vs_Median_MAE_Reduction_Percent"] = 100 * (
            pairs["Median"] - pairs["SecureFedSteel"]) / pairs["Median"].replace(0, np.nan)
    pairs.to_csv(batch / "paired_comparison.csv", index=False)
    with pd.ExcelWriter(batch / "SecureFedSteel_SteelBench_Results.xlsx", engine="openpyxl") as writer:
        f.to_excel(writer, sheet_name="Final_Test", index=False)
        summary.to_excel(writer, sheet_name="Mean_Std", index=False)
        pairs.to_excel(writer, sheet_name="Paired_Methods", index=False)
        r.to_excel(writer, sheet_name="Validation_Rounds", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    # Main plot: challenging sign-flipping at two compromised clients.
    subset = summary[(summary["Attack"] == "sign_flip") & (summary["Malicious_N"] == 2)]
    for (cfg, method), frame in subset.groupby(["Configuration", "Method"]):
        ax.plot(frame["Attack_Scale"], frame["MAE_mean"], marker="o", label=f"{cfg}: {method}")
    ax.set(xlabel="Sign-flipping attack strength", ylabel="Test MAE (mean across seeds)",
           title="SteelBench: sign-flipping with two malicious clients")
    ax.grid(alpha=0.25)
    if not subset.empty:
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(batch / "steelbench_poisoning_comparison.png", dpi=240)
    plt.close(fig)


def main():
    a = options()
    torch.set_num_threads(2)
    paths = setup_paths(a)
    datasets, features = load_configs(paths)
    train = datasets["A"]["ready"]["train"]
    raw_target = train["target_original"].to_numpy(dtype=float)
    scaled_target = train["tensile_strength"].to_numpy(dtype=float)
    # Recover the scale used in the stored model_ready file; no refitting.
    target_std = float(np.std(raw_target, ddof=0))
    target_mean = float(np.mean(raw_target))
    if target_std <= 0 or not np.allclose((raw_target - target_mean) / target_std,
                                         scaled_target, atol=5e-5):
        raise ValueError("Saved target scaler does not match model-ready training targets")
    batch = batch_dir(a.out_dir)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update({"A_path": str(paths["A"]), "B_path": str(paths["B"]),
                   "features": features, "train_target_mean": target_mean,
                   "train_target_std": target_std,
                   "normalization": "Precomputed pooled training-only normalization: NOT private",
                   "client_status": "Simulated, not industrial plants",
                   "test_usage": "Final evaluation only; no test-driven model selection",
                   "model_method": "Reuse aggregator from securefedsteel_proposed.py"})
    (batch / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nSECUREFEDSTEEL — STEELBENCH CONFIGURATION A/B EVALUATION", flush=True)
    print("Results:", batch.resolve(), flush=True)
    print("Quick test" if a.quick else "Full experiment", flush=True)
    finals, all_rounds = [], []
    count = 0
    try:
        for seed in a.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            initial = copy.deepcopy(MLP(len(features)).state_dict())
            for cfg, ds in datasets.items():
                scenarios = [("none", 0.0, 0)]
                if a.quick:
                    scenarios += [("sign_flip", a.attack_scales[0], 1)]
                else:
                    scenarios += [(attack, s, n) for attack in ATTACKS
                                  for n in a.malicious_counts for s in a.attack_scales]
                for attack, strength, bad_count in scenarios:
                    for method in METHODS:
                        tag = f"{cfg}_seed{seed}_{attack}_scale{strength:g}_bad{bad_count}_{method}"
                        file_path = batch / "individual_runs" / f"{tag}.csv"
                        result, history = execute(ds, features, initial, seed, method,
                                                  attack, strength, bad_count, a,
                                                  file_path, target_mean, target_std)
                        entry = {"Configuration": cfg, "Seed": seed, "Attack": attack,
                                 "Attack_Scale": strength, "Malicious_N": bad_count,
                                 "Method": method, **result}
                        finals.append(entry)
                        all_rounds.extend([{"Configuration": cfg, "Seed": seed,
                                            "Attack": attack, "Attack_Scale": strength,
                                            "Malicious_N": bad_count, "Method": method,
                                            **row} for row in history])
                        count += 1
                        # Save after each completed scenario; do not overwrite earlier batches.
                        pd.DataFrame(finals).to_csv(batch / "final_results.csv", index=False)
                        pd.DataFrame(all_rounds).to_csv(batch / "validation_rounds.csv", index=False)
                        print(f"[{count:03d}] {cfg} seed={seed} {method:14s} "
                              f"attack={attack:18s} strength={strength:g} bad={bad_count} "
                              f"MAE={result['MAE']:.3f} R2={result['R2']:.3f} "
                              f"PICP={result['PICP']:.3f}", flush=True)
    finally:
        if finals:
            write_reports(batch, finals, all_rounds)
    print("\nCOMPLETE: scenarios:", count, flush=True)
    print("Results workbook:", batch / "SecureFedSteel_SteelBench_Results.xlsx", flush=True)
    print("Upload that workbook for validation; results are not evidence of formal security guarantees.")


if __name__ == "__main__":
    main()
