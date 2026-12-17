import pandas as pd
from pathlib import Path

script_dir = Path(__file__).resolve().parent
csv_path = script_dir / "dataset.csv"

df = pd.read_csv(csv_path, encoding="cp1252")

annotators = ["ANNOTATOR1", "ANNOTATOR2", "ANNOTATOR3"]

# Majority voting
df["LABEL"] = df[annotators].mode(axis=1)[0].astype(int)

# Menampilkan distribusi label akhir
print(df["LABEL"].value_counts())

# Menyimpan hasil majority voting
df.to_csv(
    script_dir / "dataset_majority_voting.csv",
    index=False,
    encoding="utf-8-sig"
)