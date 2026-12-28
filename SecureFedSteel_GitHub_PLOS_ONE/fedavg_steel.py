
from pathlib import Path
import copy
import random
import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------------
# 1. Experiment configuration
# -----------------------------------------

SEED = 42
NUM_CLIENTS = 5
ROUNDS = 20
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.003

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

DATA_DIR = Path("federated_data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "NT", "QT", "TT", "C", "Si", "Mn",
    "P", "S", "Ni", "Cr", "Cu", "Mo",
    "RR", "dA", "dB", "dC"
]

TARGET = "Tensile"

# -----------------------------------------
# 2. Load federated datasets
# -----------------------------------------

clients = []

for i in range(1, NUM_CLIENTS + 1):
    path = DATA_DIR / f"client_{i}.csv"
    df = pd.read_csv(path)
    clients.append(df)

test_df = pd.read_csv(DATA_DIR / "global_test.csv")

# Prototype-only preprocessing:
# Fit scalers on pooled training data.
# Future privacy-preserving implementation
# must use federated normalization statistics.
all_train = pd.concat(clients, ignore_index=True)

x_scaler = StandardScaler()
y_scaler = StandardScaler()

x_scaler.fit(all_train[FEATURES])
y_scaler.fit(all_train[[TARGET]])

client_tensors = []

for df in clients:
    x = x_scaler.transform(df[FEATURES])
    y = y_scaler.transform(df[[TARGET]])

    client_tensors.append((
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    ))

x_test = torch.tensor(
    x_scaler.transform(test_df[FEATURES]),
    dtype=torch.float32
)

y_test = test_df[TARGET].to_numpy()

# -----------------------------------------
# 3. PyTorch regression model
# -----------------------------------------

class SteelMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(len(FEATURES), 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)

# -----------------------------------------
# 4. Local client training
# -----------------------------------------

def train_client(global_state, x, y):
    model = SteelMLP()
    model.load_state_dict(global_state)
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_fn = nn.MSELoss()

    for epoch in range(LOCAL_EPOCHS):
        optimizer.zero_grad()

        predictions = model(x)
        loss = loss_fn(predictions, y)

        loss.backward()
        optimizer.step()

    return {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }

# -----------------------------------------
# 5. Federated averaging
# -----------------------------------------

def fedavg(states, sample_counts):
    total = sum(sample_counts)
    new_state = {}

    for key in states[0]:
        weighted = sum(
            states[i][key].float() *
            (sample_counts[i] / total)
            for i in range(len(states))
        )

        new_state[key] = weighted

    return new_state

# -----------------------------------------
# 6. Evaluation
# -----------------------------------------

def evaluate(model):
    model.eval()

    with torch.no_grad():
        prediction_scaled = model(x_test).numpy()

    prediction = y_scaler.inverse_transform(
        prediction_scaled
    ).ravel()

    mae = mean_absolute_error(y_test, prediction)
    rmse = np.sqrt(
        mean_squared_error(y_test, prediction)
    )
    r2 = r2_score(y_test, prediction)

    return mae, rmse, r2

# -----------------------------------------
# 7. Federated training
# -----------------------------------------

global_model = SteelMLP()
history = []

print("\nSECUREFEDSTEEL FEDAVG EXPERIMENT")
print("=" * 60)

print("Clients:", NUM_CLIENTS)
print("Training samples:", len(all_train))
print("Testing samples:", len(test_df))
print("Federated rounds:", ROUNDS)

for round_number in range(1, ROUNDS + 1):
    global_state = copy.deepcopy(
        global_model.state_dict()
    )

    local_states = []
    sample_counts = []

    for x, y in client_tensors:
        local_state = train_client(
            global_state, x, y
        )

        local_states.append(local_state)
        sample_counts.append(len(x))

    averaged_state = fedavg(
        local_states, sample_counts
    )

    global_model.load_state_dict(
        averaged_state
    )

    mae, rmse, r2 = evaluate(global_model)

    history.append({
        "Round": round_number,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(
        f"Round {round_number:02d} | "
        f"MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f} | "
        f"R2: {r2:.4f}"
    )

# -----------------------------------------
# 8. Save experiment results
# -----------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULTS_DIR / "fedavg_results.csv",
    index=False
)

torch.save(
    global_model.state_dict(),
    RESULTS_DIR / "fedavg_model.pt"
)

print("\nFINAL FEDAVG RESULTS")
print("=" * 60)
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\nResults saved successfully.")
