# Data folder

The dataset is **not** committed to git (it's ~470 MB). Download it yourself:

1. Go to https://www.kaggle.com/datasets/ealaxi/paysim1
2. Download the CSV (`PS_20174392719_1491204439457_log.csv`)
3. Place it in this `data/` folder.

Then run from the project root:

```bash
python src/train.py --data data/PS_20174392719_1491204439457_log.csv --shap
```
