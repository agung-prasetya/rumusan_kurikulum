import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score, f1_score,
    ConfusionMatrixDisplay, recall_score
)

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "predictions_scenario_1.csv")

models = {
    "LR": "Logistic Regression",
    "SVM": "SVM",
    "BILSTM": "BiLSTM",
    "INDOBERT": "IndoBERT",
    "XLMR": "XLM-RoBERTa"
}

y_true = df["LABEL_JENIS_RUMUSAN"]
labels = sorted(y_true.unique())

OUT = BASE_DIR / "visualizations"
OUT.mkdir(exist_ok=True)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=300)
    plt.show()
    plt.close()


# 1. Correct vs Incorrect
correct = pd.DataFrame({
    name: {
        "Correct": df[f"CORRECT_{code}"].sum(),
        "Incorrect": len(df) - df[f"CORRECT_{code}"].sum()
    }
    for code, name in models.items()
}).T

ax = correct.plot(
    kind="bar", stacked=True, figsize=(10, 5),
    color=["#2E7D32", "#C62828"], rot=0
)

for container in ax.containers:
    ax.bar_label(container, label_type="center", color="white")

plt.ylabel("Number of Samples")
plt.title("Correct and Incorrect Predictions")
save_plot("correct_incorrect")


# 2. Error Distribution
ax = df["TOTAL_WRONG"].value_counts().reindex(
    range(6), fill_value=0
).plot(kind="bar", figsize=(8, 5), rot=0)

ax.bar_label(ax.containers[0])
plt.xlabel("Number of Incorrect Models")
plt.ylabel("Number of Samples")
plt.title("Error Distribution")
save_plot("error_distribution")


# 3. Confusion Matrix
for code, name in models.items():

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        df[f"PRED_{code}"],
        labels=labels,
        cmap="Blues",
        colorbar=False
    )

    plt.title(f"Confusion Matrix - {name}")
    save_plot(f"confusion_matrix_{code}")


# 4. Accuracy and Macro F1
scores = pd.DataFrame({
    name: {
        "Accuracy": accuracy_score(
            y_true, df[f"PRED_{code}"]
        ),
        "Macro F1": f1_score(
            y_true, df[f"PRED_{code}"],
            average="macro", zero_division=0
        )
    }
    for code, name in models.items()
}).T

ax = scores.plot(kind="bar", figsize=(11, 5), rot=0)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=9)

plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Model Performance Comparison")
save_plot("model_performance")


# 5. Class Distribution
ax = y_true.value_counts().sort_index().plot(
    kind="bar", figsize=(8, 5), rot=0
)

ax.bar_label(ax.containers[0])
plt.xlabel("Class")
plt.ylabel("Number of Samples")
plt.title("Testing Class Distribution")
save_plot("class_distribution")


# 6. Recall Heatmap
recall = pd.DataFrame({
    name: recall_score(
        y_true, df[f"PRED_{code}"],
        labels=labels,
        average=None,
        zero_division=0
    )
    for code, name in models.items()
}, index=labels).T

plt.figure(figsize=(9, 5))
plt.imshow(recall, cmap="Greens", vmin=0, vmax=1)

plt.xticks(range(len(labels)), labels)
plt.yticks(range(len(models)), recall.index)

for i in range(len(models)):
    for j in range(len(labels)):
        value = recall.iloc[i, j]
        plt.text(
            j, i, f"{value:.2%}",
            ha="center", va="center",
            color="white" if value > 0.5 else "black"
        )

plt.colorbar(label="Recall")
plt.xlabel("Class")
plt.title("Per-Class Recall Heatmap")
save_plot("recall_heatmap")


# 7. Export difficult samples
df[df["TOTAL_WRONG"] == 5].to_csv(
    OUT / "all_models_wrong.csv",
    index=False,
    encoding="utf-8-sig"
)

print(scores.round(4))