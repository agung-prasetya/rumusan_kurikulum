import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, set_seed
)

SEED = 42
MAX_LEN = 256
EPOCHS = 3
BATCH_SIZE = 8

set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "dataset_jenis_rumusan.csv")

train, temp = train_test_split(
    df, test_size=0.2,
    stratify=df["LABEL_JENIS_RUMUSAN"], random_state=SEED
)

val, test = train_test_split(
    temp, test_size=0.5,
    stratify=temp["LABEL_JENIS_RUMUSAN"], random_state=SEED
)

splits = [train, val, test]

X_train, X_val, X_test = [
    d["TEKS_RUMUSAN"].tolist() for d in splits
]

y_train, y_val, y_test = [
    d["LABEL_JENIS_RUMUSAN"].astype(int).tolist() for d in splits
]

results = []

# Store test predictions in the original test-row order
predictions = test.copy().reset_index(drop=True)
model_codes = {
    "Logistic Regression": "LR",
    "SVM": "SVM",
    "BiLSTM": "BILSTM",
    "IndoBERT": "INDOBERT",
    "XLM-RoBERTa": "XLMR"
}

# ==================================================
# 3. EVALUATION
# ==================================================

def evaluate(name, pred):
    code = model_codes[name]
    predictions[f"PRED_{code}"] = np.asarray(pred, dtype=int)
    predictions[f"CORRECT_{code}"] = (
        predictions[f"PRED_{code}"] == np.asarray(y_test)
    ).astype(int)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(
            y_test, pred, average="macro", zero_division=0
        ),
        "Recall": recall_score(
            y_test, pred, average="macro", zero_division=0
        ),
        "F1-Score": f1_score(
            y_test, pred, average="macro", zero_division=0
        )
    })

# ==================================================
# 4. LOGISTIC REGRESSION AND SVM
# ==================================================

tfidf = TfidfVectorizer(
    max_features=10000, ngram_range=(1, 2)
)

Xtr = tfidf.fit_transform(X_train)
Xv = tfidf.transform(X_val)
Xte = tfidf.transform(X_test)

for name, classifier in [
    ("Logistic Regression", LogisticRegression),
    ("SVM", LinearSVC)
]:
    best_score, best_model = -1, None

    for C in [0.1, 1, 10]:
        model = classifier(
            C=C, max_iter=5000, random_state=SEED
        )
        model.fit(Xtr, y_train)

        score = f1_score(
            y_val, model.predict(Xv), average="macro"
        )

        if score > best_score:
            best_score, best_model = score, model

    evaluate(name, best_model.predict(Xte))

# ==================================================
# 5. SHARED TRAINING FUNCTION
# ==================================================

def train_model(name, model, datasets, lr):

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(BASE_DIR / "checkpoints" / name),
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            learning_rate=lr,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=1,
            seed=SEED,
            report_to="none"
        ),
        train_dataset=datasets[0],
        eval_dataset=datasets[1],
        compute_metrics=lambda p: {
            "f1": f1_score(
                p.label_ids,
                p.predictions.argmax(axis=1),
                average="macro",
                zero_division=0
            )
        }
    )

    trainer.train()
    pred = trainer.predict(datasets[2]).predictions
    evaluate(name, pred.argmax(axis=1))

# ==================================================
# 6. BILSTM
# ==================================================

vocab = {
    word: i + 2
    for i, (word, _) in enumerate(
        Counter(" ".join(X_train).lower().split())
        .most_common(10000)
    )
}

def encode(text):
    ids = [
        vocab.get(w, 1) for w in text.lower().split()
    ][:MAX_LEN] or [1]

    return ids + [0] * (MAX_LEN - len(ids))


class BiLSTM(nn.Module):

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(
            len(vocab) + 2, 128, padding_idx=0
        )
        self.lstm = nn.LSTM(
            128, 128, batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(256, 5)
        self.dropout = nn.Dropout(0.3)

    def forward(self, input_ids, labels=None):
        x = self.embedding(input_ids)

        x = nn.utils.rnn.pack_padded_sequence(
            x, (input_ids != 0).sum(1).cpu(),
            batch_first=True, enforce_sorted=False
        )

        _, (h, _) = self.lstm(x)

        logits = self.fc(
            self.dropout(torch.cat([h[-2], h[-1]], dim=1))
        )

        loss = (
            nn.CrossEntropyLoss()(logits, labels)
            if labels is not None else None
        )

        return {"loss": loss, "logits": logits}


lstm_data = [
    Dataset.from_dict({
        "input_ids": [encode(t) for t in d["TEKS_RUMUSAN"]],
        "labels": d["LABEL_JENIS_RUMUSAN"].astype(int).tolist()
    })
    for d in splits
]

set_seed(SEED)
train_model("BiLSTM", BiLSTM(), lstm_data, 1e-3)

# ==================================================
# 7. INDOBERT AND XLM-ROBERTA
# ==================================================

models = {
    "IndoBERT": "indobenchmark/indobert-base-p1",
    "XLM-RoBERTa": "FacebookAI/xlm-roberta-base"
}

for name, model_id in models.items():

    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=5
    )

    # Freeze pretrained encoder; keep classification head trainable.
    for param in model.base_model.parameters():
        param.requires_grad = False

    # Keep encoder dropout disabled even when Trainer calls model.train().
    model.base_model.eval()
    def keep_encoder_eval(module, inputs):
        module.eval()
    model.base_model.register_forward_pre_hook(keep_encoder_eval)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name}: total={total:,}, trainable={trainable:,}, frozen={total-trainable:,}")

    data = [
        Dataset.from_dict({
            **dict(tokenizer(
                d["TEKS_RUMUSAN"].tolist(),
                padding="max_length",
                truncation=True,
                max_length=MAX_LEN
            )),
            "labels": d["LABEL_JENIS_RUMUSAN"].astype(int).tolist()
        })
        for d in splits
    ]

    train_model(name, model, data, 1e-3)

    del model
    torch.cuda.empty_cache()

# ==================================================
# 8. RESULTS
# ==================================================

# Export individual predictions for error analysis
correct_cols = [f"CORRECT_{code}" for code in model_codes.values()]
predictions["TOTAL_CORRECT"] = predictions[correct_cols].sum(axis=1)
predictions["TOTAL_WRONG"] = len(model_codes) - predictions["TOTAL_CORRECT"]

predictions.to_csv(
    BASE_DIR / "predictions_scenario_1.csv",
    index=False, encoding="utf-8-sig"
)

results = pd.DataFrame(results)

print("\nSCENARIO 1: TEXT-ONLY CLASSIFICATION")
print(results.round(4).to_string(index=False))

results.to_csv(
    BASE_DIR / "results_scenario_1.csv", index=False
)

results.set_index("Model").plot(
    kind="bar", figsize=(12, 5), rot=0
)

plt.title("Scenario 1 - Text-only Classification")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(BASE_DIR / "scenario_1.png", dpi=300)
plt.show()