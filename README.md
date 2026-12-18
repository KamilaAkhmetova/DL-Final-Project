# LSTM vs. Transformer for Kazakh and Russian product reviews

**Research question.** Does a fine-tuned pretrained multilingual Transformer classify real product
reviews better than an LSTM trained from scratch?

**Task.** Input: one product review in Russian, Kazakh or a mix of both. Output: one of 4 categories.
**Main comparison:** fine-tuned Transformer vs. LSTM baseline. **Main metric:** macro-F1 on my own test set.

**Domain.** Reviews of dietary supplements and vitamins (magnesium, vitamin D, iron, omega-3, collagen, etc.).

---

## 1. Categories and labeling rules

The rules were written before the final labeling pass. A review gets **exactly one** label.

| label | meaning |
|---|---|
| `no_complaint` | The author states no problem. Positive reviews, neutral reviews, and "too early to judge" reviews. |
| `no_effect` | The author used the product and says it did not help or that no change is visible. |
| `side_effect` | The author (or a child) had a bad physical reaction after taking it: insomnia, shortness of breath, itching, tooth darkening, etc. |
| `product_issue` | A problem with the product or the purchase itself: fake or suspected fake, expired, empty or burst capsules, missing items, wrong description, **taste, smell, capsule size, composition**, damaged or missing packaging, delivery, price. |

### Priority rule (several problems in one review)

If a review contains more than one kind of complaint, the label is chosen by this order:

`side_effect` > `product_issue` > `no_effect` > `no_complaint`

`no_complaint` is used only if the review contains no complaint at all.

### Unclear cases

| case | rule | example |
|---|---|---|
| Several complaints | Priority rule decides. | id 165: large capsules + smell + taste + stomach ache after taking → `side_effect` |
| Praise together with a complaint | The complaint decides; praise does not cancel it. | id 96: "Хороший, Solgar не нуждается в рекламе, дороговато." → `product_issue` (price) |
| Effect is good, but a side effect appears | `side_effect`. | id 120: "Жақсы көмектесті бізгі. ... тісі қарайып қалды." → `side_effect` |
| Author has just started and says "let's see" | Not a complaint → `no_complaint`. | id 83: "Товар получила вовремя. Начала пить. Посмотрим результат." → `no_complaint` |
| Author has been taking it and noticed nothing so far | `no_effect`, even if they will continue. | id 34: "Пропила одну упаковку, особых изменений нет, попробую взять другие." → `no_effect` |
| Taste, smell, capsule size, composition | Property of the product, not a side effect → `product_issue`. | id 187: "Вкус ужасный." → `product_issue`; id 152: too little vitamins in the composition → `product_issue` |
| Packaging, delivery, price | Merged into `product_issue`. | id 95: "...не упаковано от слова совсем." → `product_issue` |
| Doubt that the product is genuine | `product_issue` if it is the only complaint. If the review is mainly about no effect and the "fake" is only a guess, the main complaint decides. | id 160 ("не поняла, оригинал это или нет") → `product_issue`; id 157 ("никакого эффекта... видать не оригинальный") → `no_effect` |
| Child's reaction | Counts like an adult's reaction. | id 186: "Ребенка тошнило сразу после применения." → `side_effect` |
| Meaningless or empty text | Removed from the test set. | |

### More examples (id → label)

- `no_complaint`: 47 «Пью стала спокойнее.» · 66 «Спасибо за своевременную доставку!» · 123 «Балаға алдым, жақсы ішіп жатыр, бізге ем болсын.» · 14 «Уақытында келді. Нәтижесін алдағы уақытта көреміз деп ойлаймын.»
- `no_effect`: 164 «Пью третью неделю. Нет какого либо эффекта и изменений. Просто реклама.» · 101 «я эффекта не почувствовал.» · 138 «Алдым 5 күннен бері ішіп жатырмын, айтарлыктай нәтиже көрмедім.»
- `side_effect`: 173 «...мне не подошёл, поносит от него...» · 179 (shortness of breath and fast heartbeat after taking) · 154 (nausea and constipation) · 148 (could not sleep after taking)
- `product_issue`: 62 (capsules burst and stuck together) · 57 (120 capsules ordered, 100 received) · 155 (described as powder, arrived as capsules) · 97 «капсулы очень большие...»

## 2. Language labels

| `lang` | rule |
|---|---|
| `ru` | The review is written in Russian. |
| `kk` | The review is written in Kazakh. International words such as витамин, коллаген, магний, энергия do not count as Russian. |
| `mixed` | Kazakh text that contains at least one Russian word or phrase (code-switching), including Russian words with Kazakh suffixes (e.g. «заказымды»), or a text with both Russian and Kazakh sentences. |

Example: id 9 «Капсула ішуге ыңғайлы тым үлкен емес. Результат көргенде тағы өзгертіп жазармын.» → `mixed` (one Russian word).

## 3. Test set

File: `data/test/test.csv`. Columns: `id, text, label, lang, source, author_id, is_synthetic`.

**Number of reviews by class and language group**

| class | ru | kk | mixed | total |
|---|---|---|---|---|
| `no_complaint` | 71 | 37 | 17 | 125 |
| `no_effect` | 14 | 1 | 1 | 16 |
| `side_effect` | 8 | 1 | 2 | 11 |
| `product_issue` | 17 | 2 | 4 | 23 |
| **all** | 110 | 41 | 24 | 175 |

- Sources: kaspi.kz (162), ozon.ru (13). Reviews are real reviews of different supplements by different customers; `is_synthetic = 0` for every row.
- Collected by hand: reviews were copied manually from public product pages, no automated scraping.
- Labeled by hand by one annotator (me), according to the rules above.
- Duplicates removed, including shortened copies of the same review.
- Anonymization: no names, phones, addresses, order numbers or links. Personal medical details (diagnoses, lab values) were removed or replaced with `[...]`; `author_id` is a code, not a name.
- The test set is never used for training or for choosing settings. It is evaluated once at the end.
- The training data will come from **other** sources than the test set (not kaspi.kz and not ozon.ru).

### Known limitations of the test set

- `no_effect` (16) and `side_effect` (11) have fewer than 20 reviews, so macro-F1 is sensitive to a single mistake in these classes.
- `side_effect` has only 1 Kazakh review and 2 mixed ones; per-language scores for Kazakh and mixed reviews mostly measure `no_complaint`, so they will be analysed with examples as well as numbers.
- About 93 % of the reviews come from one site (kaspi.kz), so results may not transfer to other shops.
- One annotator, no second-annotator agreement.
- The class distribution is imbalanced (about 71 % `no_complaint`), which is why the main metric is macro-F1 and not accuracy.

## 4. Validate the test set

```bash
python src/xlsx_to_csv.py test_cleaned.xlsx   # xlsx is kept locally and not committed (.gitignore)
python src/validate_test.py                   # checks columns, labels, languages, duplicates, personal data
```

Environment used so far: Python 3.12, pandas 2.2.2, openpyxl 3.1.5, numpy 2.2.1 (Windows).

## 5. Repository layout

```
data/test/test.csv          hand-labeled test set (frozen)
data/raw/train_pool.csv     labeled training pool (later)
data/processed/             train/val split (created by prepare_data.py)
src/                        data preparation, training, evaluation, demo
results/                    experiment log, test predictions, plots
report/                     report PDF and slides
```

## 6. Results

To be added after training: experiment log, 3-seed comparison (mean ± std of macro-F1), confusion matrices,
error analysis for Kazakh, Russian and mixed reviews, one negative result, trained weights, one-cell demo.
