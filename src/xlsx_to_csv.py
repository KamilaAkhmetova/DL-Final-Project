"""
xlsx_to_csv.py: превращает xlsx в CSV (UTF-8) для репозитория.

Примеры (из корня проекта):
  python src/xlsx_to_csv.py train_1.xlsx data/raw/train_pool.csv --drop-source ozon.ru
  python src/xlsx_to_csv.py test_cleaned.xlsx data/test/test.csv      # заблокировано: тест уже заморожен

Путь для результата нужно указывать всегда, чтобы случайно не перезаписать не тот файл.
"""
import argparse
import os
import sys

import pandas as pd

FROZEN_TEST = os.path.normpath("data/test/test.csv")

parser = argparse.ArgumentParser()
parser.add_argument("src", help="входной xlsx")
parser.add_argument("dst", help="куда записать csv")
parser.add_argument("--drop-source", nargs="*", default=[],
                    help="источники, строки которых не нужно переносить (например ozon.ru)")
args = parser.parse_args()

# Тест уже закоммичен и не должен меняться: не даём перезаписать его случайно.
if os.path.normpath(args.dst) == FROZEN_TEST and os.path.exists(args.dst) and os.path.getsize(args.dst) > 0:
    print("ОШИБКА: data/test/test.csv уже существует и заморожен. Не перезаписываю.")
    sys.exit(1)

df = pd.read_excel(args.src)

# убираем пробелы по краям, иначе "ru " и "ru" будут считаться разными значениями
for col in ["text", "label", "lang", "source", "author_id"]:
    df[col] = df[col].astype(str).str.strip()

if args.drop_source:
    before = len(df)
    df = df[~df["source"].isin(args.drop_source)]
    print(f"Убрано строк из источников {args.drop_source}: {before - len(df)}")

# utf-8 обязательно: иначе буквы ә, ғ, қ, ң, ө, ұ, ү, һ, і превратятся в мусор
df.to_csv(args.dst, index=False, encoding="utf-8")
print("Записано строк:", len(df), "->", args.dst)
