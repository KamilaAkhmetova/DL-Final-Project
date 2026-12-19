"""
common.py: общие вещи для всех обучающих скриптов (LSTM, Transformer, оценка).

Главное правило проекта: обучающие скрипты НИКОГДА не читают data/test/test.csv.
Тест открывает только evaluate.py, один раз в конце.
"""
import csv
import os
import platform
import random
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

# Порядок классов фиксирован: индекс в этом списке и есть номер класса для модели.
LABELS = ["no_complaint", "no_effect", "side_effect", "product_issue"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

TRAIN_PATH = "data/processed/train.csv"
VAL_PATH = "data/processed/val.csv"
LOG_PATH = "results/experiment_log.csv"

LOG_COLUMNS = [
    "timestamp", "run_name", "model", "seed", "status", "tokenizer", "max_len", "vocab_size",
    "emb_dim", "hidden", "dropout", "lr", "batch_size", "class_weights", "use_synthetic",
    "freeze_encoder", "n_train", "n_val", "best_epoch", "epochs_run",
    "val_loss", "val_acc", "val_macro_f1", "train_seconds", "device", "torch_version",
    "command", "notes",
]


def set_seed(seed):
    """Фиксируем все источники случайности, чтобы запуск можно было повторить."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"cpu ({platform.processor() or platform.machine()})"


def load_split(use_synthetic=True):
    """Читает train и val. Синтетику можно выключить (для эксперимента «с ней и без неё»)."""
    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)
    if not use_synthetic:
        train = train[train["is_synthetic"] == 0].reset_index(drop=True)
    return train, val


def labels_to_ids(series):
    return series.map(LABEL2ID).to_numpy()


def compute_metrics(y_true, y_pred):
    """Accuracy и macro-F1. macro-F1 считает F1 каждого класса и берёт среднее: все классы равноправны."""
    labels = list(range(len(LABELS)))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
    }


def log_experiment(row):
    """Дописывает строку в results/experiment_log.csv (в том числе для неудачных запусков)."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    row = dict(row)
    row.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    need_header = (not os.path.exists(LOG_PATH)) or os.path.getsize(LOG_PATH) == 0
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if need_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in LOG_COLUMNS})


def command_line():
    """Точная команда запуска: пишется в лог, чтобы любой результат можно было повторить."""
    return "python " + " ".join(sys.argv)
