
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_DIR = Path(r"E:\My Paper\Steel\Datasets")

files = list(DATA_DIR.rglob("NIMS Fatigue.csv"))

if not files:
    raise FileNotFoundError("NIMS Fatigue.csv not found")

df = pd.read_csv(files[0])

features = [
    "NT", "QT", "TT", "C", "Si", "Mn",
    "P", "S", "Ni", "Cr", "Cu", "Mo",
    "RR", "dA", "dB", "dC"
]

composition_features = [
    "C", "Si", "Mn", "P", "S",
    "Ni", "Cr", "Cu", "Mo"
]

target = "Tensile"

data = df[features + [target]].dropna().copy()

# Exact chemical-composition grouping.
# Different heat treatments of the same composition
# will remain within the same partition.
groups = pd.util.hash_pandas_object(
    data[composition_features],
    index=False
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        data[features],
        data[target],
        groups=groups
    )
)

X_train = data.iloc[train_idx][features]
X_test = data.iloc[test_idx][features]

y_train = data.iloc[train_idx][target]
y_test = data.iloc[test_idx][target]

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

train_groups = set(groups.iloc[train_idx])
test_groups = set(groups.iloc[test_idx])

print("\nSECUREFEDSTEEL GROUPED VALIDATION")
print("=" * 50)

print("Total records:", len(data))
print("Unique composition groups:", groups.nunique())
print("Training records:", len(train_idx))
print("Testing records:", len(test_idx))

print(
    "Composition groups shared across train/test:",
    len(train_groups.intersection(test_groups))
)

print("\nGROUPED-SPLIT PERFORMANCE")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\nGrouped validation completed.")
