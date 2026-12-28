
from pathlib import Path
import pandas as pd

dataset_dir = Path(r"E:\My Paper\Steel\Datasets")

print("SECUREFEDSTEEL DATASET CHECK")
print("=" * 45)

for file in dataset_dir.rglob("*"):
    if not file.is_file():
        continue

    if file.suffix.lower() in [".csv", ".xlsx", ".xls"]:
        print(f"\nDataset: {file.name}")

        try:
            if file.suffix.lower() == ".csv":
                df = pd.read_csv(file)
            else:
                df = pd.read_excel(file)

            print("Rows:", df.shape[0])
            print("Columns:", df.shape[1])
            print("Column names:", list(df.columns))
            print("\nFirst 5 records:")
            print(df.head().to_string(index=False))

        except Exception as e:
            print("Error reading file:", e)

print("\nDataset inspection completed.")
