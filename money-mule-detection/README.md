# Money Mule Detection

Detecting **money mule accounts** — accounts that receive fraudulent money and
quickly forward it to hide the trail — in mobile-money transaction data.

A single mule transaction looks perfectly normal on its own. The giveaway is the
*pattern*: money comes in and is immediately pushed back out, often emptying the
account. This project engineers features that capture that pass-through behaviour
and trains models to flag it.

## Why this is a hard (and interesting) problem

- **Extreme class imbalance** — only ~0.13% of transactions are fraud. A model
  that predicts "never fraud" would be 99.87% accurate and completely useless.
  So we optimise for **recall** and **AUC-PR**, not accuracy.
- **No single-transaction tell** — the signal is behavioural, so feature
  engineering matters more than model choice.
- **Explainability** — a real risk team can't act on a black-box score, so the
  model is made to explain *why* it flagged each account (SHAP).

## Dataset

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) — 6.3M synthetic
mobile-money transactions over a simulated 30 days, with a real `isFraud` label.
Fraud only ever occurs in `TRANSFER` and `CASH_OUT` transactions, so the pipeline
focuses there.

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
   (usually the best performer).

All evaluated with precision, recall, confusion matrix, **AUC-PR** (main metric),
and AUC-ROC.

## Setup

```bash
git clone <your-repo-url>
cd money-mule-detection
pip install -r requirements.txt
```

Download the dataset into `data/` (see [`data/README.md`](data/README.md)), then:

```bash
python src/train.py --data data/PS_20174392719_1491204439457_log.csv --shap
```

`--shap` adds per-feature explainability output (drop it for a faster run).

## Project structure

```
money-mule-detection/
├── data/               # dataset goes here (gitignored)
│   └── README.md
├── src/
│   └── train.py        # full pipeline: load → features → train → evaluate → explain
├── notebooks/          # optional exploration
├── requirements.txt
├── .gitignore
└── README.md
```

## Key takeaways

- Accuracy is the wrong metric for rare-event problems; recall and AUC-PR tell the
  real story.
- Behavioural feature engineering beats throwing raw columns at a bigger model.
- Explainability (SHAP) turns a score into something a human analyst can act on.

---

*Built as a learning project on the PaySim synthetic dataset. Not production code.*
