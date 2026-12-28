r"""SecureFedSteel multi-attacker / multi-strategy evaluation (research prototype).

Requires securefedsteel_proposed.py and securefedsteel_ablation.py in the same
folder, plus federated_data/client_1.csv ... client_5.csv and global_test.csv.

QUICK: .\.venv\Scripts\python.exe -u securefedsteel_multiattack.py --quick
FULL:  .\.venv\Scripts\python.exe -u securefedsteel_multiattack.py

This is a simulated federated-learning security evaluation, not evidence of
real multi-plant deployment or confidentiality. Training normalization uses
pooled fit-only statistics, as in the existing prototype.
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

import securefedsteel_proposed as core
import securefedsteel_ablation as abl

BASE = Path(__file__).resolve().parent
METHODS = ("FedAvg", "Median", "TrimmedMean", "SecureFedSteel_Full")
ATTACKS = ("sign_flip", "gaussian_noise", "model_replacement")


def parse_args():
    p = argparse.ArgumentParser(description="SecureFedSteel multiple attackers/attack families")
    p.add_argument("--quick", action="store_true", help="Smoke test: one seed, scale, 2 attacker counts, 3 attacks")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 21, 42, 52, 62])
    p.add_argument("--attack-scales", type=float, nargs="+", default=[1.0, 5.0, 10.0])
    p.add_argument("--malicious-counts", type=int, nargs="+", default=[1, 2])
    p.add_argument("--attacks", nargs="+", choices=ATTACKS, default=list(ATTACKS))
    p.add_argument("--malicious-ids", type=int, nargs="+", default=[5, 4],
                   help="Ordered client IDs: 1 attacker uses first; 2 attackers use first two")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--attack-start", type=int, default=6)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--max-client-weight", type=float, default=0.40)
    p.add_argument("--lambda-distance", type=float, default=0.8)
    p.add_argument("--lambda-temporal", type=float, default=0.4)
    p.add_argument("--min-reliability", type=float, default=0.10)
    p.add_argument("--max-distance-score", type=float, default=10.0)
    p.add_argument("--max-temporal-score", type=float, default=2.0)
    p.add_argument("--clip-multiplier", type=float, default=2.0)
    p.add_argument("--server-lr", type=float, default=1.0)
    p.add_argument("--data-dir", type=Path, default=BASE / "federated_data")
    p.add_argument("--out-dir", type=Path, default=BASE / "results" / "securefedsteel_multiattack")
    a = p.parse_args()
    if a.quick:
        a.seeds = [42]
        a.attack_scales = [5.0]
    if (not a.seeds or not a.attack_scales or not a.malicious_counts or not a.attacks
            or a.rounds < 1 or a.local_epochs < 1 or a.lr <= 0
            or a.attack_start < 1 or any(s <= 0 for s in a.attack_scales)
            or any(n not in (1, 2) for n in a.malicious_counts)
            or len(set(a.malicious_ids)) != len(a.malicious_ids)
            or len(a.malicious_ids) < max(a.malicious_counts)
            or any(cid < 1 or cid > 5 for cid in a.malicious_ids)
            or not 0 < a.alpha < 1 or not 0.2 <= a.max_client_weight <= 1
            or not 0 < a.min_reliability <= 1 or a.clip_multiplier <= 0
            or a.lambda_distance < 0 or a.lambda_temporal < 0
            or a.max_distance_score <= 0 or a.max_temporal_score <= 0
            or a.server_lr <= 0):
        p.error("Invalid settings; use 1 or 2 malicious clients with valid IDs and positive scales")
    return a


def apply_attack(update, kind, strength, seed, round_no, cid, benign_norm):
    """Attack applies only to a malicious client's transmitted *model update*.

    sign_flip: -strength * original delta
    gaussian_noise: original delta + strength*reference_norm*unit Gaussian vector
    model_replacement: strength*reference_norm*unit vector directed against
                       benign update (normalized opposite direction)
    Each strategy is distinct; strength units are not directly equivalent.
    No test data are used to choose attack values.
    """
    u = update.detach().clone()
    eps = 1e-12
    norm = max(float(benign_norm), eps)
    if kind == "sign_flip":
        return -strength * u
    if kind == "gaussian_noise":
        gen = torch.Generator(device="cpu").manual_seed(
            int(seed * 1000003 + round_no * 1009 + cid * 17) % (2 ** 63 - 1))
        noise = torch.randn(u.shape, generator=gen, dtype=u.dtype)
        noise = noise / torch.linalg.vector_norm(noise).clamp_min(eps)
        return u + strength * norm * noise
    if kind == "model_replacement":
        # A magnitude-controlled anti-update: model-update replacement rather
        # than a trained targeted backdoor. Not a stealth/optimized attack.
        return -strength * norm * u / torch.linalg.vector_norm(u).clamp_min(eps)
    raise ValueError(kind)


def one_run(seed, condition, attack, scale, bad_ids, method, init_state,
            fit_clients, val, cal, test, y_scaler, args, out_dir):
    model = core.SteelMLP()
    model.load_state_dict(copy.deepcopy(init_state))
    old = [None] * len(fit_clients)
    sizes = [len(xy[0]) for xy in fit_clients]
    history = []
    for rnd in range(1, args.rounds + 1):
        state = copy.deepcopy(model.state_dict())
        clean_updates = [core.local_train(state, xy, args) for xy in fit_clients]
        # Robust scale is based on the honest client update norms for an
        # experimental *reference attack magnitude*. This is an oracle threat
        # parameter, not information available to a real adversary.
        honest = [u for cid, u in enumerate(clean_updates, 1) if cid not in bad_ids]
        norm_ref = float(torch.stack([torch.linalg.vector_norm(u) for u in honest]).median())
        updates = []
        for cid, u in enumerate(clean_updates, 1):
            if condition == "Poisoned" and rnd >= args.attack_start and cid in bad_ids:
                u = apply_attack(u, attack, scale, seed, rnd, cid, norm_ref)
            updates.append(u)
        state_next, metadata = abl.aggregate(state, updates, sizes, method, old, args)
        model.load_state_dict(state_next)
        old = [u.detach().clone() for u in updates]
        v = core.scores(val[1], core.predictions(model, val, y_scaler))
        history.append({"Seed": seed, "Condition": condition, "Attack": attack,
                        "Scale": scale, "Malicious_N": len(bad_ids) if condition == "Poisoned" else 0,
                        "Malicious_IDs": ",".join(map(str, bad_ids)) if condition == "Poisoned" else "",
                        "Method": method, "Round": rnd,
                        "Val_MAE": v["MAE"], "Val_RMSE": v["RMSE"], "Val_R2": v["R2"], **metadata})
    pred = core.predictions(model, test, y_scaler)
    score = core.scores(test[1], pred)
    conformal, interval = core.conformal_interval(model, cal, test, y_scaler, args.alpha)
    label = "clean" if condition == "Clean" else f"{attack}_scale_{scale:g}_bad_{len(bad_ids)}"
    tag = f"seed_{seed}_{label}_{method}"
    pd.DataFrame(history).to_csv(out_dir / (tag + "_rounds.csv"), index=False)
    interval.to_csv(out_dir / (tag + "_intervals.csv"), index=False)
    return {"Seed": seed, "Condition": condition, "Attack": attack,
            "Scale": scale, "Malicious_N": len(bad_ids) if condition == "Poisoned" else 0,
            "Malicious_IDs": ",".join(map(str, bad_ids)) if condition == "Poisoned" else "",
            "Method": method, "Fit_N": sum(sizes), "Validation_N": len(val[1]),
            "Calibration_N": len(cal[1]), "Test_N": len(test[1]),
            **score, **conformal, "Final_Val_MAE": history[-1]["Val_MAE"]}, history


def export(batch, finals, histories):
    df = pd.DataFrame(finals)
    df.to_csv(batch / "final_results.csv", index=False)
    pd.DataFrame(histories).to_csv(batch / "validation_rounds.csv", index=False)


def summarize(batch, finals, histories):
    df = pd.DataFrame(finals)
    hist = pd.DataFrame(histories)
    metrics = ["MAE", "RMSE", "R2", "PICP", "MPIW"]
    keys = ["Condition", "Attack", "Malicious_N", "Scale", "Method"]
    group = df.groupby(keys, dropna=False)[metrics].agg(["mean", "std"])
    group.columns = [f"{metric}_{stat}" for metric, stat in group.columns]
    group = group.reset_index()
    group.to_csv(batch / "statistical_summary.csv", index=False)
    poisoned = df[df.Condition == "Poisoned"].copy()
    paired = poisoned.pivot(index=["Seed", "Attack", "Malicious_N", "Scale"],
                            columns="Method", values="MAE").reset_index()
    for name in ("Median", "TrimmedMean", "FedAvg"):
        paired[f"Secure_Reduction_vs_{name}_Percent"] = 100 * (
            paired[name] - paired["SecureFedSteel_Full"]) / paired[name].replace(0, np.nan)
    paired.to_csv(batch / "paired_comparison.csv", index=False)
    clean = df[df.Condition == "Clean"]["Seed Method MAE RMSE R2 PICP MPIW".split()].copy()
    clean.to_csv(batch / "clean_controls.csv", index=False)
    with pd.ExcelWriter(batch / "SecureFedSteel_Multiattack_Results.xlsx", engine="openpyxl") as writer:
        for sheet, table in (("Final_Test", df), ("Mean_Std", group),
                             ("Paired", paired), ("Clean_Controls", clean),
                             ("Validation_Rounds", hist)):
            table.to_excel(writer, sheet_name=sheet, index=False)
    # Two separate figures: one for each attacker count; compare robust methods.
    for n in sorted(poisoned.Malicious_N.unique()):
        fig, axes = plt.subplots(1, len(ATTACKS), figsize=(15, 4.5), sharey=False)
        for ax, kind in zip(axes, ATTACKS):
            for method in ("Median", "TrimmedMean", "SecureFedSteel_Full"):
                sub = group[(group.Condition == "Poisoned") &
                            (group.Attack == kind) & (group.Malicious_N == n) &
                            (group.Method == method)].sort_values("Scale")
                if len(sub):
                    ax.errorbar(sub.Scale, sub.MAE_mean,
                                yerr=sub.MAE_std.fillna(0), marker="o", capsize=2,
                                label=method)
            ax.set_title(kind.replace("_", " "))
            ax.set_xlabel("Attack strength (within attack family)")
            ax.set_ylabel("Final test MAE (mean ± SD)")
            ax.grid(alpha=0.25)
        axes[-1].legend(fontsize=8)
        fig.suptitle(f"SecureFedSteel: {n} malicious client(s)")
        fig.tight_layout()
        fig.savefig(batch / f"robust_comparison_{n}_attackers.png", dpi=220)
        plt.close(fig)
    print("\nMEAN TEST MAE: POISONED CONDITIONS")
    print(group[group.Condition == "Poisoned"][
        ["Attack", "Malicious_N", "Scale", "Method", "MAE_mean", "MAE_std", "PICP_mean"]
    ].to_string(index=False))
    print("\nSaved results:", batch.resolve(), flush=True)
    print("Caveats: source-simulated clients; one fixed split; pooled fit scalers; "
          "no general robustness or conformal coverage guarantee.", flush=True)


def main():
    args = parse_args()
    torch.set_num_threads(2)
    fit_frames, val, cal, test = core.read_data(args)
    fit_clients, val, cal, test, ys = core.create_tensors(fit_frames, val, cal, test)
    stem = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    batch = args.out_dir / stem
    suffix = 1
    while batch.exists():
        batch = args.out_dir / f"{stem}_{suffix}"
        suffix += 1
    individual = batch / "individual_runs"
    individual.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update({"fit_client_sizes": [len(x) for x, _ in fit_clients],
                     "validation_n": len(val[1]), "calibration_n": len(cal[1]),
                     "test_n": len(test[1]), "source_script": "securefedsteel_proposed.py / securefedsteel_ablation.py",
                     "warning": "Research prototype; normalized using pooled fit samples; attack strength units differ across attack families"})
    (batch / "configuration.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print("SECUREFEDSTEEL — MULTI-ATTACK EXPERIMENT", flush=True)
    print("Fit client sizes:", [len(x) for x, _ in fit_clients],
          "validation:", len(val[1]), "calibration:", len(cal[1]),
          "test:", len(test[1]), flush=True)
    total = len(args.seeds) * len(METHODS) * (1 + len(args.attacks) * len(args.attack_scales) * len(args.malicious_counts))
    print(f"Scenarios to execute: {total}; rounds per scenario: {args.rounds}", flush=True)
    finals, histories = [], []
    for seed in args.seeds:
        core.seed_everything(seed)
        init = copy.deepcopy(core.SteelMLP().state_dict())
        # Clean controls are run ONCE per seed, not redundantly per attack strength.
        for method in METHODS:
            result, rounds = one_run(seed, "Clean", "none", 0.0, (), method, init,
                                     fit_clients, val, cal, test, ys, args, individual)
            finals.append(result); histories.extend(rounds)
            export(batch, finals, histories)
            print(f"{len(finals):3d}/{total} seed={seed} Clean {method:22s} MAE={result['MAE']:.3f}", flush=True)
        for n in args.malicious_counts:
            ids = tuple(args.malicious_ids[:n])
            for attack in args.attacks:
                for scale in args.attack_scales:
                    for method in METHODS:
                        result, rounds = one_run(seed, "Poisoned", attack, scale, ids, method,
                                                 init, fit_clients, val, cal, test, ys, args, individual)
                        finals.append(result); histories.extend(rounds)
                        export(batch, finals, histories)
                        print(f"{len(finals):3d}/{total} seed={seed} attackers={n} "
                              f"{attack:18s} scale={scale:g} {method:22s} "
                              f"MAE={result['MAE']:.3f} R2={result['R2']:.3f}", flush=True)
    summarize(batch, finals, histories)


if __name__ == "__main__":
    main()
