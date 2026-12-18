import re
import pandas as pd

df = pd.read_csv("data/test/test.csv")

# та же нормализация, что в validate_test.py
df["norm"] = df["text"].map(lambda t: re.sub(r"\W+", " ", str(t).lower()).strip())

dups = df[df["norm"].duplicated(keep=False)].sort_values("norm")
print("ДУБЛИКАТЫ (пары идут подряд):")
print(dups[["id", "label", "lang", "text"]].to_string())

print("\nСТАРЫЕ МЕТКИ:")
old = df[df["label"].isin(["quality_fake", "delivery_price", "positive"])]
print(old[["id", "label", "text"]].to_string())