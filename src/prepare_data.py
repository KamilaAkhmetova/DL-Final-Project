import re
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 42

def norm(text: str) -> str:
    """Приводим текст к нижнему регистру и убираем пунктуацию,
    чтобы 'Супер!' и 'супер' считались одним и тем же."""
    return re.sub(r"\W+", " ", str(text).lower()).strip()

test = pd.read_csv("data/test/test.csv")
pool = pd.read_csv("data/raw/train_pool.csv")

pool["norm"] = pool["text"].map(norm)
test_norm = set(test["text"].map(norm))

# 1) дубликаты внутри пула
pool = pool.drop_duplicates("norm")
# 2) ничего из теста не должно попасть в трейн
pool = pool[~pool["norm"].isin(test_norm)]
# 3) источники трейна и теста не должны пересекаться
overlap = set(pool["source"]) & set(test["source"])
assert not overlap, f"Источники пересекаются с тестом: {overlap}"

# 4) делим по авторам: все отзывы одного автора в одном сплите
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
train_idx, val_idx = next(gss.split(pool, groups=pool["author_id"]))
train, val = pool.iloc[train_idx], pool.iloc[val_idx]

train.drop(columns="norm").to_csv("data/processed/train.csv", index=False)
val.drop(columns="norm").to_csv("data/processed/val.csv", index=False)
print(len(train), len(val))
print(train["label"].value_counts())
print(train["lang"].value_counts())