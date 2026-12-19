"""
train_lstm.py: BiLSTM-классификатор отзывов, обученный С НУЛЯ (бейзлайн).

Конвейер: текст -> токены -> номера слов -> Embedding -> BiLSTM -> Dropout -> Linear -> 4 класса.
Читает только train.csv и val.csv. Тест не трогает (его открывает только evaluate.py).

Примеры запуска из корня проекта:
  python src/train_lstm.py --seeds 42 43 44                      # главный бейзлайн, 3 сида
  python src/train_lstm.py --seeds 42 --name lstm_char --tokenizer char
  python src/train_lstm.py --seeds 42 --name lstm_nosynth --no-synthetic
"""
import argparse
import copy
import os
import re
import time
import traceback
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

from common import (LABELS, command_line, compute_metrics, device_name, get_device, labels_to_ids,
                    load_split, log_experiment, set_seed)

PAD, UNK = 0, 1   # номера служебных токенов: заполнитель и неизвестное слово


# ---------------------------------------------------------------- токенизация и словарь
def tokenize(text, mode):
    """word: слова (буквы и цифры, подходит и для казахских букв). char: отдельные символы."""
    text = str(text).lower()
    if mode == "char":
        return list(re.sub(r"\s+", " ", text.strip()))
    return re.findall(r"\w+", text)


def build_vocab(texts, mode, min_freq):
    """Словарь строим ТОЛЬКО по train: слова из val и теста для модели должны быть неизвестными."""
    counter = Counter(tok for t in texts for tok in tokenize(t, mode))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for tok, freq in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
        if freq >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode(text, vocab, mode, max_len):
    ids = [vocab.get(tok, UNK) for tok in tokenize(text, mode)][:max_len]
    return ids or [UNK]          # пустой текст превращаем в один <unk>, чтобы длина была не нулевой


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, vocab, mode, max_len):
        self.items = [encode(t, vocab, mode, max_len) for t in texts]
        self.labels = labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return torch.tensor(self.items[i]), int(self.labels[i])


def collate(batch):
    """Склеиваем отзывы разной длины в один батч: короткие добиваем нулями (PAD) до самого длинного."""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    ids = pad_sequence(seqs, batch_first=True, padding_value=PAD)
    return ids, lengths, torch.tensor(labels)


# ---------------------------------------------------------------- модель
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, n_classes, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)   # слово -> вектор (учится с нуля)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids, lengths):
        x = self.drop(self.emb(ids))
        # pack: LSTM не читает нули-заполнители, иначе обратное направление начинало бы с мусора
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        feat = torch.cat([h[-2], h[-1]], dim=1)     # итоговые состояния вперёд и назад, склеены
        return self.fc(self.drop(feat))             # логиты четырёх классов


# ---------------------------------------------------------------- обучение и оценка
def run_epoch_eval(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    with torch.no_grad():
        for ids, lengths, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            n += len(labels)
            preds.extend(logits.argmax(1).cpu().tolist())
            trues.extend(labels.cpu().tolist())
    return total_loss / n, np.array(preds), np.array(trues)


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
    mode = args.tokenizer
    max_len = args.max_len or (300 if mode == "char" else 64)

    vocab = build_vocab(train_df["text"], mode, args.min_freq)
    y_train, y_val = labels_to_ids(train_df["label"]), labels_to_ids(val_df["label"])
    train_ds = ReviewDataset(train_df["text"], y_train, vocab, mode, max_len)
    val_ds = ReviewDataset(val_df["text"], y_val, vocab, mode, max_len)
    gen = torch.Generator().manual_seed(seed)          # порядок перемешивания зависит от сида
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate)

    model = BiLSTMClassifier(len(vocab), args.emb_dim, args.hidden, len(LABELS), args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    weights = None
    if args.class_weights:
        # редкий класс получает больший вес: ошибка на нём стоит дороже. w = N / (K * n_класса)
        counts = np.bincount(y_train, minlength=len(LABELS)).clip(min=1)
        weights = torch.tensor(len(y_train) / (len(LABELS) * counts), dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    history, best = [], {"f1": -1.0, "epoch": 0, "state": None, "loss": None, "acc": None}
    start, bad_epochs = time.time(), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for ids, lengths, labels in train_loader:
            ids, labels = ids.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(ids, lengths), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)     # защита от взрыва градиентов
            optimizer.step()
            total += loss.item() * len(labels)
            n += len(labels)
        val_loss, preds, trues = run_epoch_eval(model, val_loader, criterion, device)
        m = compute_metrics(trues, preds)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss,
                        "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        print(f"seed {seed} epoch {epoch:3d} | train {total / n:.4f} | val {val_loss:.4f} | "
              f"acc {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f}")
        if m["macro_f1"] > best["f1"] + 1e-6:        # выбираем лучшую эпоху по macro-F1 на val
            best.update(f1=m["macro_f1"], epoch=epoch, state=copy.deepcopy(model.state_dict()),
                        loss=val_loss, acc=m["accuracy"])
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:           # ранняя остановка: давно нет улучшений
                print(f"ранняя остановка на эпохе {epoch}")
                break
    seconds = time.time() - start

    os.makedirs("results/models", exist_ok=True)
    torch.save({"state_dict": best["state"], "vocab": vocab, "labels": LABELS, "tokenizer": mode,
                "max_len": max_len, "emb_dim": args.emb_dim, "hidden": args.hidden,
                "dropout": args.dropout}, f"results/models/{args.name}_seed{seed}.pt")
    save_curves(history, args.name, seed)

    return {"run_name": args.name, "model": "bilstm", "seed": seed, "status": "ok", "tokenizer": mode,
            "max_len": max_len, "vocab_size": len(vocab), "emb_dim": args.emb_dim, "hidden": args.hidden,
            "dropout": args.dropout, "lr": args.lr, "batch_size": args.batch_size,
            "class_weights": int(args.class_weights), "use_synthetic": int(not args.no_synthetic),
            "n_train": len(train_df), "n_val": len(val_df), "best_epoch": best["epoch"],
            "epochs_run": len(history), "val_loss": round(best["loss"], 4), "val_acc": round(best["acc"], 4),
            "val_macro_f1": round(best["f1"], 4), "train_seconds": round(seconds, 1),
            "device": device_name(), "torch_version": torch.__version__,
            "command": command_line(), "notes": args.notes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--name", default="lstm_baseline")
    p.add_argument("--tokenizer", choices=["word", "char"], default="word")
    p.add_argument("--max-len", type=int, default=None, help="по умолчанию 64 слова или 300 символов")
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--class-weights", action="store_true")
    p.add_argument("--no-synthetic", action="store_true")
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
        except Exception as e:                       # неудачный запуск тоже попадает в лог
            traceback.print_exc()
            row = {"run_name": args.name, "model": "bilstm", "seed": seed, "status": f"failed: {e}",
                   "command": command_line(), "notes": args.notes}
        log_experiment(row)

    if scores:
        print(f"\n{args.name}: val macro-F1 по сидам {scores} -> среднее {np.mean(scores):.4f}, "
              f"std {np.std(scores):.4f}")


if __name__ == "__main__":
    main()
