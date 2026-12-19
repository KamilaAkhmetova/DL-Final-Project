import argparse
import re
import sys

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42                      # фиксируем случайность, чтобы деление можно было повторить
TEST_PATH = "data/test/test.csv"
POOL_PATH = "data/raw/train_pool.csv"
OUT_DIR = "data/processed"
VAL_FRACTION = 0.25            # примерно 25% пула уйдёт в валидацию
CONTAINMENT = 0.8              # порог "почти копии": 80% слов короткого отзыва есть в длинном
MIN_WORDS = 6                  # почти-копии ищем только у отзывов от 6 слов (у коротких только точные)

COLUMNS = ["id", "text", "label", "lang", "source", "author_id", "is_synthetic"]
LABELS = {"no_complaint", "no_effect", "side_effect", "product_issue"}
LANGS = {"ru", "kk", "mixed"}
PII_PATTERN = r"\+?\d[\d\s\-()]{8,}|@|https?://|www\."   # телефоны, почта, ссылки


def norm(text):
    """Нижний регистр и без пунктуации: 'Супер!' и 'супер' считаются одним текстом."""
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def is_near_copy(words_a, words_b):
    """Почти копия: короткий отзыв почти целиком содержится в длинном (ловит сокращённые копии)."""
    shorter = min(len(words_a), len(words_b))
    if shorter < MIN_WORDS:
        return False
    return len(words_a & words_b) / shorter >= CONTAINMENT


def fail(message):
    print("ОШИБКА:", message)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-shared-source", nargs="*", default=[],
                        help="источники, которые можно использовать и в тесте, и в трейне (только с разрешения преподавателя)")
    args = parser.parse_args()

    # ---------- 1. чтение и проверка пула ----------
    test = pd.read_csv(TEST_PATH)
    try:
        pool = pd.read_csv(POOL_PATH)
    except pd.errors.EmptyDataError:
        fail(f"{POOL_PATH} пустой: сначала добавь размеченные отзывы")

    if list(pool.columns) != COLUMNS:
        fail(f"столбцы пула должны быть {COLUMNS}, а сейчас {list(pool.columns)}")
    if pool["text"].isna().any() or (pool["text"].astype(str).str.strip() == "").any():
        fail("в пуле есть пустые тексты")
    if not pool["id"].is_unique:
        fail("id в пуле повторяются")
    bad = set(pool["label"]) - LABELS
    if bad:
        fail(f"лишние метки: {bad}")
    bad = set(pool["lang"]) - LANGS
    if bad:
        fail(f"лишние языки: {bad}")
    if not set(pool["is_synthetic"]) <= {0, 1}:
        fail("is_synthetic должен быть 0 или 1")
    pii = pool[pool["text"].str.contains(PII_PATTERN, regex=True)]
    if not pii.empty:
        fail(f"похоже на персональные данные, id: {pii['id'].tolist()}")

    # автор неизвестен: считаем каждый отзыв отдельным автором
    pool["author_id"] = pool["author_id"].fillna("").astype(str).str.strip()
    no_author = pool["author_id"] == ""
    pool.loc[no_author, "author_id"] = "solo_" + pool.loc[no_author, "id"].astype(str)

    # ---------- 2. источники пула и теста не должны совпадать ----------
    shared = (set(pool["source"]) & set(test["source"])) - set(args.allow_shared_source)
    if shared:
        fail(f"источники пула пересекаются с тестом: {shared}. "
             "Убери эти строки или (с разрешения преподавателя) запусти с --allow-shared-source")
    if args.allow_shared_source:
        print("ВНИМАНИЕ: разрешены общие источники:", args.allow_shared_source,
              "- проверь вручную, что товары и отзывы не пересекаются с тестом")

    pool["norm"] = pool["text"].map(norm)
    pool["words"] = pool["norm"].map(lambda t: set(t.split()))
    test_norms = set(test["text"].map(norm))
    test_words = [set(norm(t).split()) for t in test["text"]]

    # ---------- 3-4. удаляем копии теста и дубликаты внутри пула ----------
    dropped = []          # журнал удалённых строк
    kept_rows = []
    kept_words = []
    kept_norms = set()
    for _, row in pool.iterrows():
        if row["norm"] in test_norms:
            dropped.append((row["id"], row["source"], "точная копия отзыва из теста"))
        elif any(is_near_copy(row["words"], w) for w in test_words):
            dropped.append((row["id"], row["source"], "почти копия отзыва из теста"))
        elif row["norm"] in kept_norms:
            dropped.append((row["id"], row["source"], "дубликат внутри пула"))
        elif any(is_near_copy(row["words"], w) for w in kept_words):
            dropped.append((row["id"], row["source"], "почти копия другого отзыва пула"))
        else:
            kept_rows.append(row)
            kept_words.append(row["words"])
            kept_norms.add(row["norm"])
    pool = pd.DataFrame(kept_rows).reset_index(drop=True)

    # ---------- 5. деление на train и val по авторам ----------
    # StratifiedGroupKFold: группы = авторы (автор целиком в одной части), стратификация по меткам.
    n_splits = round(1 / VAL_FRACTION)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(splitter.split(pool, pool["label"], groups=pool["author_id"]))
    train, val = pool.iloc[train_idx], pool.iloc[val_idx]

    # контроль: ни один автор и ни один текст не лежат в обеих частях
    assert not set(train["author_id"]) & set(val["author_id"]), "автор попал и в train, и в val"
    assert not set(train["norm"]) & set(val["norm"]), "один текст попал и в train, и в val"

    # ---------- сохранение ----------
    out_cols = COLUMNS
    train[out_cols].to_csv(f"{OUT_DIR}/train.csv", index=False, encoding="utf-8")
    val[out_cols].to_csv(f"{OUT_DIR}/val.csv", index=False, encoding="utf-8")
    pd.DataFrame(dropped, columns=["id", "source", "reason"]).to_csv(
        f"{OUT_DIR}/dropped.csv", index=False, encoding="utf-8")

    # ---------- отчёт ----------
    print(f"Прочитано строк пула: {len(pool) + len(dropped)}")
    print(f"Удалено: {len(dropped)}")
    if dropped:
        print(pd.DataFrame(dropped, columns=["id", "source", "reason"])["reason"].value_counts().to_string())
    print(f"\nОсталось: {len(pool)}  ->  train {len(train)}, val {len(val)}")
    print("\nКлассы:")
    print(pd.DataFrame({"train": train["label"].value_counts(),
                        "val": val["label"].value_counts()}).fillna(0).astype(int).to_string())
    print("\nЯзыки:")
    print(pd.DataFrame({"train": train["lang"].value_counts(),
                        "val": val["lang"].value_counts()}).fillna(0).astype(int).to_string())
    print("\nСинтетических в train:", int(train["is_synthetic"].sum()),
          "| в val:", int(val["is_synthetic"].sum()))
    print("Источники:", pool["source"].value_counts().to_dict())

    for lab in sorted(LABELS):
        if (val["label"] == lab).sum() < 10:
            print(f"⚠ в val меньше 10 примеров класса {lab}: оценка на валидации будет шумной")
        if (train["label"] == lab).sum() < 50:
            print(f"⚠ в train меньше 50 примеров класса {lab}: добавь отзывов")
    for lang in sorted(LANGS):
        if (train["lang"] == lang).sum() < 50:
            print(f"⚠ в train меньше 50 отзывов на языке {lang}")


if __name__ == "__main__":
    main()
