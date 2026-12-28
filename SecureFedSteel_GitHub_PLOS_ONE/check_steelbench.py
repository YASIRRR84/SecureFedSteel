
from pathlib import Path
import pandas as pd

data_dir = Path(r"E:\My Paper\Steel\Datasets")

files = list(data_dir.rglob("steelbench_core_open.csv"))

if not files:
    raise FileNotFoundError(
        "SteelBench CSV not found in dataset folder"
    )

df = pd.read_csv(files[0])

print("\nSTEELBENCH DATASET INSPECTION")
print("=" * 55)

print("File:", files[0])
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\nCOLUMN NAMES:")
for col in df.columns:
    print(col)

print("\nCOLUMN DATA TYPES:")
print(df.dtypes.to_string())

print("\nMISSING VALUES:")
print(df.isnull().sum().to_string())

print("\nFIRST FIVE RECORDS:")
print(df.head().to_string(index=False))

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nInspection completed.")
