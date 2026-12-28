
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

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

target = "Tensile"

data = df[features + [target]].dropna().copy()

print("SECUREFEDSTEEL DATA VALIDATION")
print("=" * 45)

print("Total records:", len(data))
print("Exact duplicate rows:", data.duplicated().sum())
print(
    "Duplicate feature rows:",
    data.duplicated(subset=features).sum()
)
print("Missing values:", df[features + [target]].isna().sum().sum())

X_train, X_test = train_test_split(
    data,
    test_size=0.20,
    random_state=42
)

train_features = pd.MultiIndex.from_frame(
    X_train[features]
)
test_features = pd.MultiIndex.from_frame(
    X_test[features]
)

overlap = test_features.isin(train_features).sum()

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Test records matching training features:", overlap)

print("\nValidation completed.")
