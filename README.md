# Competitor-Aware Price-Change Model

Predicts next month's change in a product's unit price from last month's price, competitor prices and freight, season and product attributes. A Streamlit dashboard explains each prediction with SHAP. Over six walk-forward months, RMSE is **7.61** (7.67 averaged over five other random seeds) against **8.26** for keeping last month's price ("persistence"). MAE is no better: **4.14** against **4.06**. There is only a little signal beyond last month's price, and much of it depends on knowing this month's competitor prices.

## Data
Kaggle *Retail Price Optimization*: 676 product-months, 52 products, 9 categories, Jan 2017 – Aug 2018. The 595 rows with data for the previous calendar month are modelled; 52% of them have no price change (`python -m src.report`).

## How it works

### Features
`src/features.py` serves training and the dashboard. Our own price and freight enter only as last month's values. Competitors enter as log price ratios, `log(our last price / theirs)`, their own monthly price moves and freight gaps. This assumes their prices and freight for the priced month are known when we set ours, and much of the result rests on that (see Results).

### Two target leaks
Each put this month's price inside a feature.

1. An earlier version had `comp1_diff = unit_price - comp_1`. The algebra gives it away: `price change = comp_1 + comp1_diff - last month's price` holds exactly. Competitors are now compared with last month's price.
2. Checking competitor slots against our own row showed that many are copies of it: the same freight to every decimal place, the same price, and in all but one slot the same review score. They fill 27–36% of raw rows per competitor, across 32–43 products. `mask_own_listing_copies` blanks them. With them left in, the deployed model's walk-forward RMSE cut over persistence looks like 12.9% instead of 7.8%, and its MAE looks like a clear win (3.61 against persistence's 4.06, where the honest figure is 4.14).

The rule matches freight, not price. In modelled rows where a slot has our price but not our freight, our price changed just 25–28% of the time, so blanking those too would hint at "no change". Rows with a freight-blanked slot change 43–47% of the time, all other rows 48–50%. (Leak figures: `python -m src.report` → `reports/analysis.json`.)

A test checks that no feature moves if this month's price does; another shows that this check fails with the copies left in.

### Hurdle model
`predicted log(new / old price) = P(price changes) × log ratio if it changes`

A random-forest classifier gives the probability. A random-forest regressor, trained on changed months only, gives the log ratio. Its training values are clipped at the 2nd and 98th percentiles of those changed months; counting the unchanged ones, all exactly 0, would pull both limits towards zero. The result is converted to dollars.

### Evaluation
Walk-forward predicts each month of Jan–Jun 2018 from all earlier months (262 rows). The Jul–Aug 2018 holdout (75 rows) is too small to separate close models.

The two leaf sizes are tuned inside each training set (`tuned_hurdle` in `src/train.py`). Before each walk-forward month, a grid search takes the last nine earlier months in three blocks and scores each block with a model trained on the months before it, so it never sees the month being predicted. The earliest steps therefore tune on very little data. `model.pkl` uses the leaf sizes tuned on the months before the holdout and is refit on all rows.

Model family, features, target and the choice to clip were selected on walk-forward, so walk-forward numbers are slightly optimistic (by an unmeasured amount); the holdout is the untouched check, scored but never used to choose.

## Results
Errors in predicting the monthly price change, in dollars:

| Model | Walk-forward RMSE | Walk-forward MAE | Holdout RMSE | Holdout MAE |
|---|---|---|---|---|
| Persistence | 8.26 | 4.06 | 10.25 | 3.25 |
| Linear regression | 8.85 | 5.94 | 10.08 | 4.39 |
| Random forest (single) | 8.09 | 4.50 | 9.22 | 4.00 |
| Hurdle (deployed) | 7.61 | 4.14 | 9.65 | 3.75 |

Source: `python -m src.train` → `reports/metrics.json`. Walk-forward R² of the hurdle model is 0.12. Predicted and actual *final price* correlate at about 0.99 for every model, persistence included, so that shows no skill.

The first four points draw on `python -m src.report` → `reports/analysis.json`.

- RMSE: 7.8% below persistence. In 97% of 5,000 paired bootstrap resamples the model's squared error is lower than persistence's. The deployed random seed is a favourable one: over five other seeds, RMSE is 7.67 ± 0.03, and all five are above 7.61. On the 64 changes of $5 or more it is 15.0 against 16.5. It gets their direction right 61% of the time, which shows no skill: 45 were price cuts, so always guessing a cut scores 70%.
- MAE: the model beats persistence in only 31% of resamples. On the 109 product-months with no change, it still predicts a $0.81 move on average. On the other 153 it does better (6.51 against 6.95), but not by enough to make up for that.
- Competitor timing: using only competitor values from a month earlier, RMSE is 7.99 and MAE 4.42. The RMSE cut over persistence falls from 7.8% to 3.2%; the deployed model has the lower squared error in 96% of resamples.
- Single forest: it has the better holdout RMSE, but in walk-forward the hurdle model has lower squared error in 98% of resamples and lower absolute error in 99.9%. On the holdout, the hurdle model beats persistence on RMSE, not MAE.
- Drivers (`notebooks/04`): last month's price comes first, then competitor features. Competitor moves helped in walk-forward, but the holdout doesn't confirm it. Seasonality, trend and most categories barely matter.

## What was tried
Source: `python -m experiments.run_experiments` → `reports/experiments_all.csv`. Figures are walk-forward RMSE unless noted. Hurdle runs here keep one pair of leaf sizes for all six months, unlike the deployed model, which re-tunes before each month. The best such setting has `clf_min_samples_leaf` 6 and `reg_min_samples_leaf` 2.

| Tried | Outcome |
|---|---|
| Competitor features, single forest | dollar gaps 8.46; log ratios 8.42 (8.47 without min/mean); plus competitor moves 8.09. In the best hurdle setting, moves give lower squared error in 99% of resamples, absolute error in over 99.9% |
| Price history, demand, calendar, listing, review scores; single forest | each added without moves: 8.36–8.43 against 8.42. All plus moves: 8.41, losing the moves' gain |
| Also training on rows after a gap, with gap length as a feature; single forest, scored on the same rows | 7.85 against 8.09; holdout 9.26 against 9.22. Not adopted: the dashboard asks for the previous calendar month |
| Dollar, % or log-ratio target, with or without 2% clipping | clipped log ratio is best for random forest (7.78) and extra trees (7.85), just ahead of clipped % change (7.79, 7.90). Huber boosting: 8.11–8.30 |
| Model families on the clipped log ratio | untuned hurdle and MAE-loss forest tie at 7.64; other forests and extra trees 7.71–7.85; persistence 8.26. Only MAE-loss boosting beats persistence on MAE (3.97 vs 4.06; RMSE 7.85) |
| Hurdle leaf sizes and clipping | 7.62–7.64 clipped, 7.71–7.77 unclipped. Leaf sizes mattered less than the seed (5 seeds of the best setting: 7.57–7.69) |
| Leaky reference: single forest, log ratios without moves | copies left in: 7.43 instead of 8.42 |
| Rejected earlier: shrinkage, all-or-nothing hurdle, hurdle + boosting ensembles | not re-run by the current script; see git history |

## Quick start
```bash
docker compose up app                  # dashboard at http://localhost:8501
```
After retraining, add `--build` so the image picks up the new model. Or run it with local Python 3.12:
```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt    # for notebooks: requirements-notebooks.txt
pytest
streamlit run app.py
```
To reproduce the numbers above:
```bash
python -m src.train                    # model.pkl, reports/metrics.json
python -m src.report                   # reports/analysis.json (run after src.train)
python -m experiments.run_experiments  # reports/experiments_all.csv
```
`model.pkl` needs the scikit-learn version pinned in `requirements.txt`; retrain after changing it.

The tests include leakage guards, a training/dashboard feature-parity check and a dashboard smoke test. CI lints, tests, retrains to check that the walk-forward metrics are reproduced, reruns the report to check that `reports/analysis.json` is current, and health-checks the Docker image. It doesn't rerun the experiments.

## Limitations
- Small data: 52 products, 20 months (19 modelled) and a 75-row holdout.
- Weak signal: it beats "no change" on RMSE but not on MAE. Use it as a signal, not an automatic price.
- It needs this month's competitor prices: with only month-old ones, most of the RMSE gain over "no change" disappears.
- Large moves are under-predicted: on walk-forward changes of $5 or more, the predicted size averages $3.20 against an actual $13.86. It is scaled down by the probability of any change.
- Copy detection is an assumption: every slot flagged by freight also has our price here, but that is not a general rule.
- Trees can't extrapolate: the app warns when the month or last month's price is outside the training range.
- It imitates, it doesn't optimize: it predicts what this retailer did, not the profit-maximizing price. There is no demand or margin model.

## Repository structure
```text
├── data/retail_price.csv     # raw dataset
├── src/
│   ├── features.py           # all feature code
│   ├── model.py              # hurdle model
│   ├── evaluate.py           # walk-forward, holdout, metrics, baselines
│   ├── train.py              # tuning and training
│   ├── report.py             # leak, bootstrap and seed numbers
│   ├── predict.py            # inference, SHAP, input warnings
│   └── paths.py              # project root
├── experiments/              # feature / target / model search
├── notebooks/                # 01 EDA, 04 interpretation
├── reports/                  # metrics, analysis, experiment results, plots
├── tests/                    # pytest
├── app.py                    # dashboard
└── model.pkl                 # trained model bundle
```
Plus `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `pyproject.toml` and `requirements*.txt`.
