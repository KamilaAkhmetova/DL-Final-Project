import re
import sys
import pandas as pd

PATH = "data/test/test.csv"
COLUMNS = ["id", "text", "label", "lang", "source", "author_id", "is_synthetic"]
LABELS = {"no_complaint", "no_effect", "side_effect", "product_issue"}
LANGS = {"ru", "kk", "mixed"}

df = pd.read_csv(PATH)
errors = []

# 1) нужные столбцы в нужном порядке
if list(df.columns) != COLUMNS:
    errors.append(f"столбцы: {list(df.columns)}")

# 2) нет пустых текстов, id не повторяются
if df["text"].isna().any() or (df["text"].astype(str).str.strip() == "").any():
    errors.append("есть пустые тексты")
if not df["id"].is_unique:
    errors.append("id повторяются")

# 3) метки и языки только из разрешённых списков
bad = set(df["label"]) - LABELS
if bad:
    errors.append(f"лишние метки: {bad}")
bad = set(df["lang"]) - LANGS
if bad:
    errors.append(f"лишние языки: {bad}")

# 4) в тесте нет синтетики
if (df["is_synthetic"] != 0).any():
    errors.append("в тесте есть is_synthetic != 0")

# 5) дубликаты: приводим к нижнему регистру и убираем пунктуацию,
#    чтобы 'Супер!' и 'супер' считались одним отзывом
norm = df["text"].map(lambda t: re.sub(r"\W+", " ", str(t).lower()).strip())
dups = df[norm.duplicated(keep=False)]
if not dups.empty:
    errors.append(f"дубликаты, id: {dups['id'].tolist()}")

# 6) персональные данные: телефоны, ссылки, почта
pii = df[df["text"].str.contains(r"\+?\d[\d\s\-()]{8,}|@|https?://|www\.", regex=True)]
if not pii.empty:
    errors.append(f"похоже на персональные данные, id: {pii['id'].tolist()}")

if errors:
    print("ОШИБКИ:")
    for e in errors:
        print(" -", e)
    sys.exit(1)

print("Проверка пройдена. Всего отзывов:", len(df), "\n")
print(df["label"].value_counts(), "\n")
print(pd.crosstab(df["label"], df["lang"], margins=True), "\n")
print("Источники:", df["source"].value_counts().to_dict())

# предупреждения: это не ошибки, но их стоит учесть в отчёте
for lang, g in df.groupby("lang"):
    if len(g) < 20:
        print(f"⚠ {lang}: {len(g)} отзывов < 20, разбирать по примерам")
for lab, g in df.groupby("label"):
    if len(g) < 20:
        print(f"⚠ класс {lab}: {len(g)} отзывов < 20, macro-F1 будет шумным")