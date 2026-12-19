"""
demo.py: предсказание класса для НОВОГО отзыва (русский, казахский или смесь).

Работает с любым чекпойнтом из results/models/: LSTM или Transformer определяется автоматически.
Тест не читает: это просто инференс на тексте, который ты вводишь.

Запуск из корня проекта:
  python src/demo.py                                   # прогонит несколько примеров
  python src/demo.py "После капсул тошнит и болит живот"
  python src/demo.py --checkpoint results/models/lstm_baseline_seed42.pt "Пью месяц, эффекта нет"

В блокноте (одна ячейка):
  import sys; sys.path.append("src")
  from demo import classify
  classify(["Дәмі жағымсыз, бала іше алмайды"])
"""
import argparse
import glob
import sys

import torch
from torch.nn.utils.rnn import pad_sequence

from common import LABELS, get_device

# Чекпойнт по умолчанию: поменяй на тот, что лучший по ВАЛИДАЦИИ.
DEFAULT_CHECKPOINT = "results/models/transformer_distilbert_balanced_seed42.pt"

EXAMPLES = [
    "После этих капсул тошнит и болит живот.",             # ru, ожидаем side_effect
    "Пью месяц, никакого эффекта не заметила.",            # ru, ожидаем no_effect
    "Отличный магний, быстро привезли, рекомендую!",       # ru, ожидаем no_complaint
    "Дәмі жағымсыз, бала іше алмайды.",                    # kk, вкус -> product_issue
    "Заказ уақытында келді, бірақ упаковка бұзылған екен.",  # mixed, упаковка -> product_issue
]

_cache = {}   # загруженные модели храним, чтобы не читать файл при каждом вызове


def _load(path, device):
    """Читает чекпойнт и возвращает функцию texts -> вероятности классов."""
    if path in _cache:
        return _cache[path]
    ckpt = torch.load(path, map_location="cpu")

    if "vocab" in ckpt:                                   # ---- LSTM
        from train_lstm import BiLSTMClassifier, PAD, encode
        model = BiLSTMClassifier(len(ckpt["vocab"]), ckpt["emb_dim"], ckpt["hidden"],
                                 len(LABELS), ckpt["dropout"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()

        def predict(texts):
            items = [encode(t, ckpt["vocab"], ckpt["tokenizer"], ckpt["max_len"]) for t in texts]
            lengths = torch.tensor([len(x) for x in items])
            ids = pad_sequence([torch.tensor(x) for x in items], batch_first=True, padding_value=PAD)
            with torch.no_grad():
                return model(ids.to(device), lengths).softmax(1).cpu()

    else:                                                  # ---- Transformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name, max_len = ckpt["model_name"], ckpt.get("max_len", 128)
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(LABELS))
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()

        def predict(texts):
            enc = tokenizer([str(t) for t in texts], truncation=True, padding=True,
                            max_length=max_len, return_tensors="pt").to(device)
            with torch.no_grad():
                return model(**enc).logits.softmax(1).cpu()

    _cache[path] = predict
    return predict


def classify(texts, checkpoint=DEFAULT_CHECKPOINT, show=True):
    """Принимает строку или список строк, возвращает список словарей с меткой и вероятностями."""
    if isinstance(texts, str):
        texts = [texts]
    device = get_device()
    try:
        probs = _load(checkpoint, device)(texts)
    except FileNotFoundError:
        found = sorted(glob.glob("results/models/*.pt"))
        sys.exit(f"Чекпойнт {checkpoint} не найден. Доступные: {found}")

    results = []
    for text, p in zip(texts, probs):
        best = int(p.argmax())
        row = {"text": text, "label": LABELS[best], "confidence": float(p[best]),
               "probs": {lab: float(p[i]) for i, lab in enumerate(LABELS)}}
        results.append(row)
        if show:
            print(f"\n{text}\n  -> {row['label']} ({row['confidence']:.0%})")
            print("     " + " | ".join(f"{lab} {pr:.2f}" for lab, pr in row["probs"].items()))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="*", help="отзыв (в кавычках); без него запустятся примеры")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    classify(args.text or EXAMPLES, args.checkpoint)


if __name__ == "__main__":
    main()
