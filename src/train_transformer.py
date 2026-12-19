"""
train_transformer.py: мультиязычный Transformer (mBERT / DistilBERT), fine-tuning.
Тот же конвейер и те же артефакты, что у train_lstm.py:
  results/curves/{name}_seed{seed}.csv
  results/plots/{name}_seed{seed}_loss.png
  results/models/{name}_seed{seed}.pt
  запись в results/predictions/experiment_log.csv

Запуск:
  python src/train_transformer.py --seeds 42 43 44 --name transformer_mbert
  python src/train_transformer.py --seeds 42 --model distilbert-base-multilingual-cased --max-len 128
"""
import argparse
import copy
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from common import (LABELS, command_line, compute_metrics, device_name, get_device,
                    labels_to_ids, load_split, log_experiment, set_seed)


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors=None
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": torch.tensor(self.enc["input_ids"][i], dtype=torch.long),
            "attention_mask": torch.tensor(self.enc["attention_mask"][i], dtype=torch.long),
            "labels": int(self.labels[i]),
        }


def run_epoch_eval(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            n += len(labels)
            preds.extend(logits.argmax(1).cpu().tolist())
            trues.extend(labels.cpu().tolist())
    return total_loss / max(n, 1), np.array(preds), np.array(trues)


def save_curves(history, name, seed):
    import pandas as pd
    os.makedirs("results/curves", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)
    df = pd.DataFrame(history)
    df.to_csv(f"results/curves/{name}_seed{seed}.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.plot(df["epoch"], df["train_loss"], label="train loss")
        plt.plot(df["epoch"], df["val_loss"], label="validation loss")
        plt.xlabel("epoch")
        plt.ylabel("cross-entropy loss")
        plt.title(f"{name}, seed {seed}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/plots/{name}_seed{seed}_loss.png", dpi=150)
        plt.close()
    except ImportError:
        print("matplotlib не установлен: график не сохранён (pip install matplotlib)")


def train_one_seed(args, seed, train_df, val_df, device):
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS)
    ).to(device)

    if args.freeze_embeddings:
        # опционально: заморозка эмбеддингов (полезно для эксперимента/негативного результата)
        for p in model.base_model.embeddings.parameters():
            p.requires_grad = False

    y_train = labels_to_ids(train_df["label"])
    y_val = labels_to_ids(val_df["label"])

    train_ds = ReviewDataset(train_df["text"], y_train, tokenizer, args.max_len)
    val_ds = ReviewDataset(val_df["text"], y_val, tokenizer, args.max_len)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    weights = None
    if args.class_weights:
        counts = np.bincount(y_train, minlength=len(LABELS)).clip(min=1)
        weights = torch.tensor(len(y_train) / (len(LABELS) * counts), dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    history, best = [], {"f1": -1.0, "epoch": 0, "state": None, "loss": None, "acc": None}
    start, bad_epochs = time.time(), 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(labels)
            n += len(labels)

        val_loss, preds, trues = run_epoch_eval(model, val_loader, criterion, device)
        m = compute_metrics(trues, preds)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_loss": val_loss,
                        "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        print(f"seed {seed} epoch {epoch:3d} | train {total / max(n, 1):.4f} | val {val_loss:.4f} | "
              f"acc {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f}")

        if m["macro_f1"] > best["f1"] + 1e-6:
            best.update(f1=m["macro_f1"], epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        loss=val_loss, acc=m["accuracy"])
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"ранняя остановка на эпохе {epoch}")
                break

    seconds = time.time() - start

    os.makedirs("results/models", exist_ok=True)
    torch.save({"state_dict": best["state"], "labels": LABELS,
                "model_name": args.model, "max_len": args.max_len},
               f"results/models/{args.name}_seed{seed}.pt")

    save_curves(history, args.name, seed)

    return {"run_name": args.name, "model": args.model, "seed": seed, "status": "ok",
            "tokenizer": "subword", "max_len": args.max_len,
            "lr": args.lr, "batch_size": args.batch_size,
            "class_weights": int(args.class_weights), "use_synthetic": int(not args.no_synthetic),
            "freeze_embeddings": int(args.freeze_embeddings),
            "n_train": len(train_df), "n_val": len(val_df),
            "best_epoch": best["epoch"], "epochs_run": len(history),
            "val_loss": round(best["loss"], 4), "val_acc": round(best["acc"], 4),
            "val_macro_f1": round(best["f1"], 4), "train_seconds": round(seconds, 1),
            "device": device_name(), "torch_version": torch.__version__,
            "command": command_line(), "notes": args.notes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--name", default="transformer_mbert")
    p.add_argument("--model", default="bert-base-multilingual-cased",
                   help="например bert-base-multilingual-cased или distilbert-base-multilingual-cased")
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--class-weights", action="store_true")
    p.add_argument("--no-synthetic", action="store_true")
    p.add_argument("--freeze-embeddings", action="store_true")
    p.add_argument("--notes", default="")
    args = p.parse_args()

    device = get_device()
    train_df, val_df = load_split(use_synthetic=not args.no_synthetic)
    print(f"train {len(train_df)} | val {len(val_df)} | device {device_name()}")

    scores = []
    for seed in args.seeds:
        try:
            row = train_one_seed(args, seed, train_df, val_df, device)
            scores.append(row["val_macro_f1"])
        except Exception as e:
            traceback.print_exc()
            row = {"run_name": args.name, "model": args.model, "seed": seed,
                   "status": f"failed: {e}", "command": command_line(), "notes": args.notes}
        log_experiment(row)

    if scores:
        print(f"\n{args.name}: val macro-F1 по сидам {scores} -> среднее {np.mean(scores):.4f}, "
              f"std {np.std(scores):.4f}")


if __name__ == "__main__":
    main()