
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA_DIR = Path(r"E:\My Paper\Steel\Datasets")
OUT_DIR = Path("federated_data")
OUT_DIR.mkdir(exist_ok=True)

files = list(DATA_DIR.rglob("NIMS Fatigue.csv"))
if not files:
    raise FileNotFoundError("NIMS Fatigue.csv not found")

features = [
    "NT", "QT", "TT", "C", "Si", "Mn",
    "P", "S", "Ni", "Cr", "Cu", "Mo",
    "RR", "dA", "dB", "dC"
]

composition = [
    "C", "Si", "Mn", "P", "S",
    "Ni", "Cr", "Cu", "Mo"
]

target = "Tensile"

df = pd.read_csv(files[0])
df = df[features + [target]].dropna().reset_index(drop=True)

# Keep exact compositions together.
groups = pd.util.hash_pandas_object(
    df[composition], index=False
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, df[target], groups)
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

train["_group"] = groups.iloc[train_idx].to_numpy()

# Sort composition groups by carbon content.
# This produces composition-skewed non-IID clients.
group_carbon = (
    train.groupby("_group")["C"]
    .mean()
    .sort_values()
)

group_chunks = np.array_split(
    group_carbon.index.to_numpy(), 5
)

print("\nSECUREFEDSTEEL FEDERATED DATA PREPARATION")
print("=" * 55)

summary = []

for i, chunk in enumerate(group_chunks, start=1):
    client = train[train["_group"].isin(chunk)]
    client = client.drop(columns=["_group"])

    filename = OUT_DIR / f"client_{i}.csv"
    client.to_csv(filename, index=False)

    summary.append({
        "Client": i,
        "Records": len(client),
        "Groups": len(chunk),
        "Carbon_Min": client["C"].min(),
        "Carbon_Max": client["C"].max(),
        "Tensile_Mean": client[target].mean()
    })

    print(f"Client {i}: {len(client)} records")

# The test dataset remains untouched by clients.
test.to_csv(OUT_DIR / "global_test.csv", index=False)

summary_df = pd.DataFrame(summary)
summary_df.to_csv(
    OUT_DIR / "client_summary.csv", index=False
)

print("\nCLIENT SUMMARY")
print(summary_df.to_string(index=False))

print("\nGlobal test records:", len(test))

assert sum(row["Records"] for row in summary) == len(train)
assert len(test) == 72

print("\nFederated data preparation completed.")
