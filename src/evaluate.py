"""
evaluate.py: финальная оценка LSTM и Transformer на отложенном тесте.
Читает data/test/test.csv (тест не изменяется).
Сохраняет предсказания в results/predictions/.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from common import LABELS, get_device, labels_to_ids
from train_lstm import BiLSTMClassifier, ReviewDataset as LSTMReviewDataset, collate, tokenize, encode, PAD
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_test(path):
    df = pd.read_csv(path)
    # На всякий случай убеждаемся, что тест без синтетики
    if "is_synthetic" in df.columns:
        df = df[df["is_synthetic"] == 0].reset_index(drop=True)
    return df


def eval_lstm_model(pt_path, test_df, device, batch_size=64):
    ckpt = torch.load(pt_path, map_location=device)
    vocab = ckpt["vocab"]
    tokenizer_mode = ckpt.get("tokenizer", "word")
    max_len = ckpt.get("max_len", 64)
    emb_dim = ckpt.get("emb_dim", 128)
    hidden = ckpt.get("hidden", 128)
    dropout = ckpt.get("dropout", 0.3)

    model = BiLSTMClassifier(len(vocab), emb_dim, hidden, len(LABELS), dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    y_test = labels_to_ids(test_df["label"])
    ds = LSTMReviewDataset(test_df["text"], y_test, vocab, tokenizer_mode, max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    preds = []
    with torch.no_grad():
        for ids, lengths, labels in loader:
            ids = ids.to(device)
            logits = model(ids, lengths)
            preds.extend(logits.argmax(1).cpu().tolist())

    return np.array(preds), np.array(y_test)


def eval_transformer_model(pt_path, test_df, device, batch_size=32):
    ckpt = torch.load(pt_path, map_location="cpu")
    model_name = ckpt.get("model_name", "distilbert-base-multilingual-cased")
    max_len = ckpt.get("max_len", 128)
    state_dict = ckpt["state_dict"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(LABELS))
    # В state_dict могут быть ключи с префиксом "module." или без, попробуем аккуратно загрузить
    try:
        model.load_state_dict(state_dict)
    except Exception:
        # если ключи не совпадают напрямую, попробуем загрузить как есть с strict=False
        model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    enc = tokenizer(
        test_df["text"].astype(str).tolist(),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )

    y_test = labels_to_ids(test_df["label"])
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    preds = []
    with torch.no_grad():
        for i in range(0, len(input_ids), batch_size):
            batch_ids = input_ids[i:i + batch_size]
            batch_mask = attention_mask[i:i + batch_size]
            logits = model(input_ids=batch_ids, attention_mask=batch_mask).logits
            preds.extend(logits.argmax(1).cpu().tolist())

    return np.array(preds), np.array(y_test)


def summarize(y_true, y_pred, run_name, test_df, save_dir="results/predictions"):
    os.makedirs(save_dir, exist_ok=True)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=list(range(len(LABELS))))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))

    print(f"\n=== {run_name} ===")
    print(f"accuracy:  {acc:.4f}")
    print(f"macro-F1:  {macro_f1:.4f}")
    print("confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))

    # Сохраняем предсказания
    out = test_df.copy()
    out["pred_label"] = [LABELS[i] for i in y_pred]
    out["is_error"] = (y_pred != y_true).astype(int)
    out_path = os.path.join(save_dir, f"{run_name}_test_predictions.csv")
    out.to_csv(out_path, index=False)
    print(f"predictions saved to {out_path}")

    # Метрики по языкам
    print("\nPer-language breakdown:")
    for lang in ["ru", "kk", "mixed"]:
        mask = test_df["lang"] == lang
        n = int(mask.sum())
        if n == 0:
            continue
        l_acc = accuracy_score(y_true[mask], y_pred[mask])
        l_f1 = f1_score(y_true[mask], y_pred[mask], average="macro", labels=list(range(len(LABELS))))
        print(f"  {lang}: n={n} | acc={l_acc:.4f} | macro-F1={l_f1:.4f}")
        if n < 20:
            print(f"    (n<20: analyse examples instead of quoting a score)")

    # Ошибки: по 5 на каждый язык (итого >=10)
    print("\nError examples:")
    for lang in ["ru", "kk", "mixed"]:
        errs = out[(out["lang"] == lang) & (out["is_error"] == 1)].head(5)
        if len(errs) == 0:
            continue
        print(f"  [{lang}]")
        for _, row in errs.iterrows():
            print(f"    true={row['label']} pred={row['pred_label']} | {str(row['text'])[:140]}")

    return {"run_name": run_name, "accuracy": acc, "macro_f1": macro_f1}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", default="data/test/test.csv")
    p.add_argument("--models-dir", default="results/models")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    test_df = load_test(args.test)
    print(f"Test size: {len(test_df)}")
    print(test_df["lang"].value_counts())
    print(test_df["label"].value_counts())

    device = get_device()
    print(f"Device: {device}")

    rows = []
    # LSTM модели
    lstm_paths = sorted(glob.glob(os.path.join(args.models_dir, "lstm_*_seed*.pt")))
    for path in lstm_paths:
        run_name = os.path.splitext(os.path.basename(path))[0]
        try:
            preds, y_true = eval_lstm_model(path, test_df, device, args.batch_size)
            res = summarize(y_true, preds, run_name, test_df)
            rows.append(res)
        except Exception as e:
            print(f"ERROR evaluating {path}: {e}")

    # Transformer модели
    trans_paths = sorted(glob.glob(os.path.join(args.models_dir, "transformer_*_seed*.pt")))
    for path in trans_paths:
        run_name = os.path.splitext(os.path.basename(path))[0]
        try:
            preds, y_true = eval_transformer_model(path, test_df, device, args.batch_size)
            res = summarize(y_true, preds, run_name, test_df)
            rows.append(res)
        except Exception as e:
            print(f"ERROR evaluating {path}: {e}")

    if rows:
        summary_path = os.path.join("results", "predictions", "evaluation_summary.csv")
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        print(f"\nSummary saved to {summary_path}")
        print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()