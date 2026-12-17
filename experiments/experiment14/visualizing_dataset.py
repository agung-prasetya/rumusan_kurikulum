from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

script_dir = Path(__file__).resolve().parent
csv_path = script_dir / "dataset_majority_voting.csv"

df = pd.read_csv(csv_path)

# Menghitung distribusi label setiap jenis rumusan
counts = pd.crosstab(df["JENIS_RUMUSAN"], df["LABEL"])
counts = counts.reindex(["PL", "CPL", "CPMK", "SUBCPMK"])
counts = counts[[1, 0]]
counts.columns = ["Sah (1)", "Tidak Sah (0)"]

# Visualisasi
ax = counts.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 6),
    color=["#2E7D32", "#D32F2F"],
    width=0.6
)

# Menampilkan jumlah setiap label
for container in ax.containers:
    ax.bar_label(container, label_type="center", color="white")

# Menampilkan jumlah total setiap jenis rumusan
for i, total in enumerate(counts.sum(axis=1)):
    ax.text(i, total + 10, str(total), ha="center")

plt.title("Distribusi Label Berdasarkan Jenis Rumusan")
plt.xlabel("Jenis Rumusan")
plt.ylabel("Jumlah Rumusan")
plt.xticks(rotation=0)
plt.ylim(0, counts.sum(axis=1).max() * 1.1)
plt.legend()
plt.tight_layout()
plt.show()