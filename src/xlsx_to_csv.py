import sys
import pandas as pd

# путь к xlsx берём из командной строки, по умолчанию test_cleaned.xlsx
src = sys.argv[1] if len(sys.argv) > 1 else "test_cleaned.xlsx"
df = pd.read_excel(src)

# убираем пробелы по краям, иначе "ru " и "ru" будут считаться разными значениями
for col in ["text", "label", "lang", "source", "author_id"]:
    df[col] = df[col].astype(str).str.strip()

# utf-8 обязательно: иначе буквы ә, ғ, қ, ң, ө, ұ, ү, һ, і превратятся в мусор
df.to_csv("data/test/test.csv", index=False, encoding="utf-8")
print("Записано строк:", len(df))