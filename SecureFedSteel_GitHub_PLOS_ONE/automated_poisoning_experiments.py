"""SecureFedSteel: automated sign-flip poisoning benchmark.

Runs 5 seeds x 5 attack scales x 4 scenarios on the EXISTING five
composition-skewed client CSV files and held-out global_test.csv.

Each experiment batch is stored in a NEW timestamped folder, preserving
older batches. Scenario-level results are written immediately, so a
partially completed batch remains available after interruption.

This is a RESEARCH PROTOTYPE, not a validated security/privacy solution:
scalers use pooled TRAINING data, and the test set is evaluated every round
for reporting only. Do not use test scores to tune parameters.
"""

from __future__ import annotations

import copy
import json
import random
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots without opening GUI windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn

# ----- CONFIGURATION (no other edits necessary) -----
SEEDS = [11, 21, 42, 52, 62]
ATTACK_SCALES = [1.0, 3.0, 5.0, 7.0, 10.0]
ROUNDS = 20
LOCAL_EPOCHS = 5
LR = 0.003
ATTACK_START = 6
MALICIOUS_CLIENT_ID = 5  # Client numbers are 1-based.
NUM_CLIENTS = 5

FEATURES = ["NT", "QT", "TT", "C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo", "RR", "dA", "dB", "dC"]
TARGET = "Tensile"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "federated_data"
RESULTS_ROOT = BASE_DIR / "results" / "automated_poisoning"
SCENARIOS = (
    ("Clean_FedAvg", False, "fedavg"),
    ("Clean_Median", False, "median"),
    ("Poisoned_FedAvg", True, "fedavg"),
    ("Poisoned_Median", True, "median"),
)


def create_run_folder() -> Path:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    base = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    for n in range(1000):
        candidate = RESULTS_ROOT / (base if n == 0 else f"{base}_{n}")
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("Unable to allocate a new experiment folder")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SteelMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(FEATURES), 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_data():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Missing folder: {DATA_DIR}\nFirst run prepare_federated_data.py")
    client_frames = []
    for i in range(1, NUM_CLIENTS + 1):
        path = DATA_DIR / f"client_{i}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing client file: {path}")
        df = pd.read_csv(path)
        client_frames.append(df)
    test_path = DATA_DIR / "global_test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test file: {test_path}")
    test_df = pd.read_csv(test_path)
    for label, df in [(f"client_{i}", f) for i, f in enumerate(client_frames, 1)] + [("global_test", test_df)]:
        missing = sorted(set(FEATURES + [TARGET]).difference(df.columns))
        if missing:
            raise ValueError(f"{label}: missing columns {missing}")
        if df.empty:
            raise ValueError(f"{label}: empty dataset")
        if df[FEATURES + [TARGET]].isna().any().any():
            raise ValueError(f"{label}: missing values found; inspect data")
        if not np.isfinite(df[FEATURES + [TARGET]].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: non-finite values found")

    # Fit ONLY on training records (no held-out-test leakage).
    train_all = pd.concat(client_frames, ignore_index=True)
    x_scaler = StandardScaler().fit(train_all[FEATURES])
    y_scaler = StandardScaler().fit(train_all[[TARGET]])
    client_tensors = [
        (
            torch.tensor(x_scaler.transform(df[FEATURES]), dtype=torch.float32),
            torch.tensor(y_scaler.transform(df[[TARGET]]), dtype=torch.float32),
        )
        for df in client_frames
    ]
    test_x = torch.tensor(x_scaler.transform(test_df[FEATURES]), dtype=torch.float32)
    test_y = test_df[TARGET].to_numpy(dtype=float)
    return client_tensors, test_x, test_y, y_scaler, [len(f) for f in client_frames]


def train_local(state: dict, x: torch.Tensor, y: torch.Tensor) -> dict:
    model = SteelMLP()
    model.load_state_dict(state)
    model.train()
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    for _ in range(LOCAL_EPOCHS):
        optim.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.step()
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def flip_and_scale(local_state: dict, global_state: dict, scale: float) -> dict:
    return {k: global_state[k] - scale * (local_state[k] - global_state[k]) for k in local_state}


def aggregate(states: list[dict], counts: list[int], method: str) -> dict:
    out = {}
    total = sum(counts)
    for key in states[0]:
        stacked = torch.stack([s[key] for s in states])
        if method == "median":
            out[key] = stacked.median(dim=0).values
        else:
            out[key] = sum((states[i][key] * (counts[i] / total) for i in range(len(states))))
    return out


def evaluate(model: SteelMLP, x_test: torch.Tensor, y_test: np.ndarray, y_scaler: StandardScaler):
    model.eval()
    with torch.no_grad():
        pred_scaled = model(x_test).numpy()
    pred = y_scaler.inverse_transform(pred_scaled).ravel()
    return (
        float(mean_absolute_error(y_test, pred)),
        float(np.sqrt(mean_squared_error(y_test, pred))),
        float(r2_score(y_test, pred)),
    )


def run_scenario(seed, scale, name, attacked, method, initial_state, client_tensors, test_x, test_y, y_scaler):
    # Each method and attack-strength starts at IDENTICAL weights for this seed.
    model = SteelMLP()
    model.load_state_dict(copy.deepcopy(initial_state))
    history = []
    for rnd in range(1, ROUNDS + 1):
        global_state = copy.deepcopy(model.state_dict())
        local_states = []
        counts = []
        for client_id, (x, y) in enumerate(client_tensors, 1):
            local = train_local(global_state, x, y)
            if attacked and client_id == MALICIOUS_CLIENT_ID and rnd >= ATTACK_START:
                local = flip_and_scale(local, global_state, scale)
            local_states.append(local)
            counts.append(len(x))
        model.load_state_dict(aggregate(local_states, counts, method))
        mae, rmse, r2 = evaluate(model, test_x, test_y, y_scaler)
        history.append({
            "Seed": seed,
            "Attack_Scale": scale,
            "Scenario": name,
            "Round": rnd,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })
    return pd.DataFrame(history)


def save_reports(batch_dir, histories):
    data = pd.concat(histories, ignore_index=True)
    data.to_csv(batch_dir / "all_rounds.csv", index=False)
    finals = data[data["Round"] == ROUNDS].copy()
    finals.to_csv(batch_dir / "final_results.csv", index=False)
    summary = (
        finals.groupby(["Attack_Scale", "Scenario"], sort=True)[["MAE", "RMSE", "R2"]]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(batch_dir / "statistical_summary.csv", index=False)

    comparisons = finals.pivot_table(
        index=["Seed", "Attack_Scale"], columns="Scenario", values="MAE"
    ).reset_index()
    comparisons["Median_MAE_Reduction_Percent"] = (
        100 * (comparisons["Poisoned_FedAvg"] - comparisons["Poisoned_Median"])
        / comparisons["Poisoned_FedAvg"].replace(0, np.nan)
    )
    comparisons.to_csv(batch_dir / "defense_comparison.csv", index=False)
    with pd.ExcelWriter(batch_dir / "SecureFedSteel_Results.xlsx", engine="openpyxl") as writer:
        data.to_excel(writer, sheet_name="All_Rounds", index=False)
        finals.to_excel(writer, sheet_name="Final_Results", index=False)
        summary.to_excel(writer, sheet_name="Mean_Std", index=False)
        comparisons.to_excel(writer, sheet_name="Defense_Comparison", index=False)
    return finals, summary


def plot_summary(batch_dir, summary):
    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario in ("Poisoned_FedAvg", "Poisoned_Median"):
        subset = summary[summary["Scenario"] == scenario].sort_values("Attack_Scale")
        ax.errorbar(
            subset["Attack_Scale"], subset["MAE_mean"],
            yerr=subset["MAE_std"].fillna(0), marker="o", capsize=3,
            label=scenario.replace("_", " "),
        )
    ax.set_xlabel("Attack amplification factor")
    ax.set_ylabel("Final-round MAE (mean ± SD across seeds)")
    ax.set_title("SecureFedSteel: attack strength vs prediction error")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(batch_dir / "attack_strength_vs_mae.png", dpi=300)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    client_tensors, test_x, test_y, y_scaler, counts = load_data()
    batch_dir = create_run_folder()
    per_run_dir = batch_dir / "individual_runs"
    per_run_dir.mkdir()
    config = {
        "seeds": SEEDS, "attack_scales": ATTACK_SCALES,
        "rounds": ROUNDS, "local_epochs": LOCAL_EPOCHS, "learning_rate": LR,
        "attack_start": ATTACK_START, "malicious_client": MALICIOUS_CLIENT_ID,
        "client_sizes": counts, "test_size": len(test_y),
        "features": FEATURES, "target": TARGET,
        "preprocessing": "Pooled TRAINING data scalers (not federated/private)",
        "torch_version": torch.__version__,
    }
    (batch_dir / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("SECUREFEDSTEEL AUTOMATED POISONING EXPERIMENTS", flush=True)
    print("Output folder:", batch_dir, flush=True)
    print("Client sizes:", counts, "| Held-out test records:", len(test_y), flush=True)
    histories = []
    try:
        for seed in SEEDS:
            seed_everything(seed)
            initial_state = copy.deepcopy(SteelMLP().state_dict())
            for scale in ATTACK_SCALES:
                for name, attacked, method in SCENARIOS:
                    frame = run_scenario(
                        seed, scale, name, attacked, method, initial_state,
                        client_tensors, test_x, test_y, y_scaler,
                    )
                    file_path = per_run_dir / f"seed_{seed}_attack_{scale:g}_{name}.csv"
                    frame.to_csv(file_path, index=False)
                    histories.append(frame)
                    last = frame.iloc[-1]
                    print(f"Seed={seed:2d} Attack={scale:>4g} {name:<16} "
                          f"MAE={last['MAE']:.4f} RMSE={last['RMSE']:.4f} "
                          f"R2={last['R2']:.4f}", flush=True)
                # Save checkpoints AFTER every completed seed/scale pair.
                save_reports(batch_dir, histories)
    except KeyboardInterrupt:
        print("\nInterrupted: completed scenarios are already saved.", flush=True)
        raise
    finals, summary = save_reports(batch_dir, histories)
    plot_summary(batch_dir, summary)
    print(f"\nFINAL STATISTICAL SUMMARY (round {ROUNDS}):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nComplete. Files saved at:", batch_dir, flush=True)
    print("Excel:", batch_dir / "SecureFedSteel_Results.xlsx", flush=True)


if __name__ == "__main__":
    main()