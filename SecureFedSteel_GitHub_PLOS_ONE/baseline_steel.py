
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path(r"E:\My Paper\Steel\Datasets")

matches = list(DATA_DIR.rglob("NIMS Fatigue.csv"))

if not matches:
    raise FileNotFoundError(
        "NIMS Fatigue.csv not found. Check the dataset folder."
    )

df = pd.read_csv(matches[0])

# Input features: chemical composition and process variables
features = [
    "NT", "QT", "TT", "C", "Si", "Mn", "P",
    "S", "Ni", "Cr", "Cu", "Mo", "RR",
    "dA", "dB", "dC"
]

target = "Tensile"

X = df[features].copy()
y = df[target].copy()

# Remove rows with missing values
data = pd.concat([X, y], axis=1).dropna()

X = data[features]
y = data[target]

# Basic train/test split for the initial baseline
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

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

print("\nSECUREFEDSTEEL BASELINE RESULTS")
print("=" * 45)

print("Dataset:", matches[0].name)
print("Total records:", len(data))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTARGET: TENSILE STRENGTH")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\nBaseline experiment completed successfully.")
