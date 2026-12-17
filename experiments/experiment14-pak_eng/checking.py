from matplotlib import pyplot as plt
import pandas as pd
from pathlib import Path
from statsmodels.stats.inter_rater import (
    fleiss_kappa, aggregate_raters
)

script_dir = Path(__file__).resolve().parent
csv_path = script_dir / "dataset.csv"

df = pd.read_csv(csv_path, encoding="cp1252")

ratings = df[
    ["ANNOTATOR1", "ANNOTATOR2", "ANNOTATOR3"]
].dropna()

table, categories = aggregate_raters(ratings.to_numpy())

kappa = fleiss_kappa(table, method="fleiss")

print(f"Fleiss' Kappa: {kappa:.4f}")

# Menghitung distribusi label
annotators = ["ANNOTATOR1", "ANNOTATOR2", "ANNOTATOR3"]

distribution = df[annotators].apply(pd.Series.value_counts).T
distribution = distribution.reindex(columns=[0, 1]).fillna(0)
distribution.columns = ["Tidak Sah", "Sah"]

# Visualisasi distribusi label
ax = distribution.plot(
    kind="bar",
    figsize=(9, 5),
    color=["#E57373", "#66BB6A"],
    width=0.7
)

for container in ax.containers:
    ax.bar_label(container, padding=3)

plt.title("Distribusi Label Setiap Annotator")
plt.xlabel("Annotator")
plt.ylabel("Jumlah Rumusan")
plt.xticks(rotation=0)
plt.legend(title="Label")
plt.tight_layout()
plt.savefig(
    script_dir / "distribusi_label.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


#visualisasi persentase label
percentage = distribution.div(
    distribution.sum(axis=1), axis=0
) * 100

ax = percentage.plot(
    kind="barh",
    stacked=True,
    figsize=(9, 4),
    color=["#E57373", "#66BB6A"]
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        label_type="center"
    )

plt.title("Persentase Label Setiap Annotator")
plt.xlabel("Persentase (%)")
plt.ylabel("Annotator")
plt.xlim(0, 100)
plt.legend(title="Label")
plt.tight_layout()
plt.savefig(
    script_dir / "persentase_label.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

#visualisasi tingkat kesepakatan
ratings = df[annotators].dropna()

unanimous = ratings.nunique(axis=1) == 1

agreement = pd.Series({
    "Kesepakatan Penuh (3/3)": unanimous.sum(),
    "Kesepakatan Mayoritas (2/3)": (~unanimous).sum()
})

agreement.plot(
    kind="pie",
    autopct="%1.2f%%",
    colors=["#66BB6A", "#FFB74D"],
    figsize=(6, 6),
    startangle=90,
    ylabel=""
)

plt.title("Tingkat Kesepakatan Antar-Annotator")
plt.tight_layout()
plt.savefig(
    script_dir / "tingkat_kesepakatan.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


#visualisasi fleiss kappa
from statsmodels.stats.inter_rater import (
    fleiss_kappa, aggregate_raters
)

def calculate_kappa(data):
    ratings = data[annotators].dropna()
    table, _ = aggregate_raters(ratings.to_numpy())
    return fleiss_kappa(table, method="fleiss")

results = {}

for jenis, group in df.groupby("JENIS_RUMUSAN"):
    results[jenis] = calculate_kappa(group)

results["TOTAL"] = calculate_kappa(df)

kappa = pd.Series(results)

colors = [
    "#E57373" if value < 0 else "#66BB6A"
    for value in kappa
]

ax = kappa.plot(
    kind="bar",
    color=colors,
    figsize=(9, 5)
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.4f", padding=3)

plt.axhline(0, color="black", linewidth=1)
plt.title("Fleiss' Kappa Berdasarkan Jenis Rumusan")
plt.xlabel("Jenis Rumusan")
plt.ylabel("Fleiss' Kappa")
plt.xticks(rotation=0)
plt.margins(y=0.2)
plt.tight_layout()
plt.savefig(
    script_dir / "fleiss_kappa.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()