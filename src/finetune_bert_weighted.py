"""
Stage 5b (W10) — DistilBERT re-run with class weighting.

W3's DistilBERT run beat the W1 baseline on accuracy (49.4% vs 43.3%)
but collapsed onto the majority classes: it never predicted 6 of the
10 authors and its F1-macro was far worse (0.239 vs 0.341). The two
suspected causes were (a) no class weighting in the default Trainer
loss (the TF-IDF baseline used class_weight="balanced") and (b) too
little data. W4 fixed (b) — the dataset grew 896 -> 1,595 records —
and this script fixes (a): a Trainer subclass whose cross-entropy
loss is weighted by the balanced class weights of the training split
(w_c = n_train / (n_classes * n_c)).

Everything else matches W3 (distilbert-base-uncased, 3 epochs,
lr 2e-5, batch 8, max length 64) and the split is the exact W4 split
(80/20, random_state=42, stratified -> 1,276 train / 319 test), so the
challenger is judged against the serving model v2.0.0 on the same
held-out quotes. The serving model is re-scored on that split inside
this script so the comparison is paired, not copied from old files.

Promotion rule (W6): the challenger is promoted only if it beats
v2.0.0 on BOTH test accuracy and test F1-macro.

The fine-tuned weights (~265 MB) are NOT committed: GitHub's
web-upload flow caps files at 25 MB. Metrics, per-class report and
confusion matrix are committed in models/bert_weighted_w10.json.

Usage:
    python src/finetune_bert_weighted.py [--epochs 3] [--lr 2e-5] [--batch 8]
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 64
SERVING_MODEL = "models/quote_author_classifier.joblib"


class QuoteDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True, max_length=MAX_LEN
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (the W10 fix)."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Class-weighted DistilBERT challenger vs serving v2.0.0"
    )
    parser.add_argument("--inp", default="data/processed/quotes_processed.csv")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(RANDOM_STATE)
    df = pd.read_csv(args.inp)
    le = LabelEncoder().fit(df["label"])
    print(f"labels ({len(le.classes_)}): {list(le.classes_)}")

    # Exact W4 split recipe — same held-out quotes the serving model is
    # judged on in W5's error analysis.
    X_train, X_test, y_train_s, y_test_s = train_test_split(
        df["text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    y_train = le.transform(y_train_s)
    y_test = le.transform(y_test_s)
    print(f"train: {len(X_train)} | test: {len(X_test)}")

    # --- Paired baseline: serving v2.0.0 on this exact test split ---
    serving = joblib.load(SERVING_MODEL)
    serving_pred_s = serving.predict(list(X_test))
    serving_pred = le.transform(serving_pred_s)
    serving_acc = accuracy_score(y_test, serving_pred)
    serving_f1 = f1_score(y_test, serving_pred, average="macro")
    print(
        f"serving v2.0.0 on this split: acc {serving_acc:.4f} | "
        f"f1-macro {serving_f1:.4f}"
    )

    # --- Balanced class weights from the training split only ---
    weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(le.classes_)), y=y_train
    )
    class_weights = torch.tensor(weights, dtype=torch.float32)
    print("class weights:", {l: round(float(w), 3) for l, w in zip(le.classes_, weights)})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    n_truncated = sum(len(tokenizer.encode(t)) > MAX_LEN for t in df["text"])
    print(f"quotes longer than {MAX_LEN} tokens (truncated): {n_truncated}/{len(df)}")

    train_ds = QuoteDataset(X_train, y_train, tokenizer)
    test_ds = QuoteDataset(X_test, y_test, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(le.classes_)
    )
    model.config.id2label = {i: l for i, l in enumerate(le.classes_)}
    model.config.label2id = {l: i for i, l in enumerate(le.classes_)}

    steps_per_epoch = int(np.ceil(len(train_ds) / args.batch))
    training_args = TrainingArguments(
        output_dir="models/bert_weighted_checkpoints_tmp",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=16,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=int(0.1 * steps_per_epoch * args.epochs),
        seed=RANDOM_STATE,
        logging_steps=20,
        save_strategy="no",
        report_to=[],
        dataloader_num_workers=0,
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        class_weights=class_weights,
    )
    trainer.train()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(test_ds), 16):
            batch = {
                k: torch.tensor(v[i : i + 16])
                for k, v in test_ds.encodings.items()
            }
            logits = model(**batch).logits
            preds.extend(torch.argmax(logits, dim=-1).tolist())
    y_true = list(y_test)
    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average="macro")
    never_predicted = [
        le.classes_[i]
        for i in range(len(le.classes_))
        if i not in set(preds)
    ]
    print(f"weighted DistilBERT test accuracy: {acc:.4f} | f1-macro: {f1:.4f}")
    print(f"classes never predicted: {never_predicted}")
    print(
        classification_report(
            y_true, preds, target_names=list(le.classes_), zero_division=0
        )
    )

    promoted = bool(acc > serving_acc and f1 > serving_f1)
    results = {
        "week": 10,
        "model": MODEL_NAME,
        "experiment": "class-weighted fine-tune (balanced CE loss), W4 dataset",
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch,
        "max_len": MAX_LEN,
        "class_weights": {
            l: round(float(w), 4) for l, w in zip(le.classes_, weights)
        },
        "test_accuracy": round(float(acc), 4),
        "f1_macro": round(float(f1), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_labels": int(len(le.classes_)),
        "labels": list(le.classes_),
        "classes_never_predicted": list(never_predicted),
        "serving_v2_0_0_same_split": {
            "test_accuracy": round(float(serving_acc), 4),
            "f1_macro": round(float(serving_f1), 4),
        },
        "delta_accuracy_vs_serving": round(float(acc - serving_acc), 4),
        "delta_f1_macro_vs_serving": round(float(f1 - serving_f1), 4),
        "w3_unweighted_reference": {
            "note": (
                "W3 ran on the smaller W1 dataset/split (716 train / 180 test): "
                "acc 0.494, f1-macro 0.239, 6 classes never predicted. "
                "Not the same test set — context only, not a paired comparison."
            ),
            "test_accuracy": 0.4944,
            "f1_macro": 0.2387,
            "classes_never_predicted": 6,
        },
        "promotion_rule": "must beat serving v2.0.0 on BOTH accuracy and F1-macro",
        "promoted": promoted,
        "classification_report": classification_report(
            y_true, preds, target_names=list(le.classes_),
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "weights_committed": False,
        "weights_note": (
            "Fine-tuned weights (~265 MB) not committed: GitHub web upload "
            "caps files at 25 MB. Re-run this script to reproduce them."
        ),
    }
    out = Path("models/bert_weighted_w10.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"saved metrics -> {out}")
    print(f"PROMOTED: {promoted}")


if __name__ == "__main__":
    main()
