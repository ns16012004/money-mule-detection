# Money Mule Detection

Detecting **money mule accounts** — accounts that receive fraudulent money and
quickly forward it to hide the trail — in mobile-money transaction data.

A single mule transaction looks perfectly normal on its own. The giveaway is the
*pattern*: money comes in and is immediately pushed back out, often emptying the
account. This project engineers features that capture that pass-through behaviour
and trains models to flag it.

## Why this is a hard (and interesting) problem

- **Extreme class imbalance** — only ~0.3% of the relevant transactions are fraud.
  A model that predicts "never fraud" would be over 99% accurate and completely
  useless. So we optimise for **recall** and **AUC-PR**, not accuracy.
- **No single-transaction tell** — the signal is behavioural, so feature
  engineering matters more than model choice.
- **Explainability** — a real risk team can't act on a black-box score, so the
  model is made to explain *why* it flagged each account (SHAP).

## Dataset

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) — 6.3M synthetic
mobile-money transactions over a simulated 30 days, with a real `isFraud` label.
Fraud only ever occurs in `TRANSFER` and `CASH_OUT` transactions, so the pipeline
focuses there (~2.77M transactions).

The CSV is **not** committed to this repo — see [`data/README.md`](data/README.md)
for the download link.

## Feature engineering

| Feature | What it captures |
|---|---|
| `errorBalanceOrig` | Sender's balance math doesn't reconcile — strong fraud signal |
| `errorBalanceDest` | Recipient's balance math doesn't reconcile |
| `origEmptiedOut` | Account fully emptied after sending (classic mule move) |
| `movedWholeBalance` | Entire balance moved in one transaction |
| `type_CASH_OUT` | Cash-out vs. transfer |
| raw balances & amount | Base transaction context |

## Models

1. **Logistic Regression** — scaled, class-weighted baseline.
2. **Random Forest** — class-weighted ensemble.
3. **XGBoost** — gradient boosting with `scale_pos_weight` for imbalance
   (best performer).

All evaluated with precision, recall, confusion matrix, **AUC-PR** (main metric),
and AUC-ROC.

## Results

Evaluated on a held-out test set of 831,123 transactions (2,464 actual fraud cases).

| Model | Recall | Precision | AUC-PR | False alarms | Frauds missed |
|---|---|---|---|---|---|
| Logistic Regression | 0.9959 | 0.9804 | 0.9962 | 49 | 10 |
| Random Forest | 0.9959 | 0.9988 | 0.9964 | 3 | 10 |
| **XGBoost** | 0.9959 | 0.9899 | **0.9967** | 25 | 10 |

All three models catch **~99.6% of mule accounts** (2,454 of 2,464). XGBoost
edges ahead on AUC-PR; Random Forest produces the fewest false alarms.

**Confusion matrix (XGBoost):**ySim synthetic dataset. Not production code.*
