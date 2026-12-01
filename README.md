# Retail Price Optimization: Competitor-Aware Price Recommendation

An end-to-end ML pipeline and Streamlit dashboard that recommends next month's unit price for a product from last month's price, competitor prices and freight (this month and last), seasonality, and product attributes. Each recommendation comes with a SHAP explanation.

## Overview
Retailers often set prices without systematically accounting for competitors or seasonality. This project uses the Kaggle *Retail Price Optimization* dataset: **52 products across 9 categories, 676 product-months, Jan 2017 – Aug 2018**. It predicts the **month-over-month change in unit price**. The dashboard adds that change to last month's price to give a recommended price.

## How it works
* **Leak-free features.** Every input is known *before* the month being priced. Our own price and freight enter only as last month's values. Competitors enter as **log price ratios**, `log(our last price / competitor price)`, which are scale-free: being 10% dearer means the same for a $20 item and a $300 one. Each competitor's **own move** since last month, the ratios to the cheapest and average competitor, and freight gaps are included too.
* **Two target leaks, and how to spot them.** Both are fixed.
  1. An earlier version computed competitor gaps from our *current* price, the quantity being predicted: `comp1_diff = unit_price - comp_1`. The definition gives it away: `price change = comp_1 + comp1_diff - last month's price` holds exactly, so the feature carried this month's price. Competitors are now compared with last month's price.
  2. Comparing each competitor slot with our own row for the same month shows that it is often **a copy of our own listing**: identical price and freight (down to freight averages like 12.93333333), and in all but one case the same review score. In the 676 raw rows this hits 27–36% of rows per competitor, across 32–43 of the 52 products (`notebooks/01` prints these counts). `mask_own_listing_copies` in `src/features.py` blanks those slots before training, and the forests handle the gaps natively. Left in, the leak made the model look much better than it is: a 13% RMSE cut over persistence instead of the honest 7.9%.

  `tests/test_features.py` guards against both leaks: if we had charged a different price this month, no feature may change.
* **"Last month" means the previous calendar month.** Months that follow a gap in a product's history are dropped, leaving 595 usable rows.
* **Hurdle model** (`src/model.py`). About 52% of product-months have *no* price change, so the model splits the question in two:
  `expected change = P(price changes) × expected size if it changes`.
  A random-forest classifier gives the probability. A random-forest regressor, trained only on months where the price changed, predicts the size as a log ratio, with extreme training moves clipped at 2%. The result is converted back to dollars.
* **Time-aware evaluation.** Every score comes from months the model was not trained on. Hyperparameters are tuned with expanding-window CV cut on calendar months.
* **Explainability.** The app explains each dollar prediction with SHAP's model-agnostic permutation explainer (about 1 second per click; the contributions sum exactly to the prediction). `notebooks/04` cross-checks global importance against permutation importance.

## Results
Target = monthly price change ($). Reproduce with `python -m src.train`, which writes `reports/metrics.json`.

**Walk-forward**: each month of Jan–Jun 2018 is predicted by a model trained on all earlier months, 262 product-months. This is the main comparison.

| Model | RMSE | MAE |
|---|---|---|
| Persistence (keep last month's price) | 8.26 | **4.06** |
| Linear regression | 8.85 | 5.94 |
| Single random forest (original settings) | 8.09 | 4.50 |
| **Hurdle model (deployed)** | **7.61** | 4.08 |

**Holdout**: Jul–Aug 2018, 75 product-months. Too small to separate close models, so it's reported for confirmation only.

| Model | RMSE | MAE |
|---|---|---|
| Persistence | 10.25 | **3.25** |
| Single random forest | **9.22** | 4.00 |
| Hurdle model (deployed) | 9.69 | 3.72 |

**The honest summary: the data carries only a little signal beyond "keep last month's price".**
* **RMSE:** the hurdle model cuts walk-forward RMSE by **7.9%** versus persistence. A paired bootstrap puts the probability that this is real at 98%. It is stable across seeds (7.59 ± 0.02).
* **Where the RMSE gain comes from:** big moves. On the 64 changes of $5 or more, RMSE falls from 16.5 to 15.0 and the model calls the direction 61% of the time; persistence can't call direction at all.
* **MAE is a tie** (4.08 vs 4.06; bootstrap 45%). On the 42% of walk-forward months with no change, the model's small predicted moves (0.72 on average) cost about what it gains elsewhere.
* **On the holdout** it beats persistence on RMSE but not MAE. The single forest edges it on holdout RMSE, but loses clearly in walk-forward (bootstrap 98% for the hurdle model).
* **R² on the price change is 0.12.** The ~0.99 Pearson correlation between predicted and actual *final price* holds for every model, persistence included, so it is not evidence of skill.
* **Main drivers** (`notebooks/04`): last month's price, then where we stood against competitors (log ratios). Competitor moves helped in walk-forward but not on the small holdout. Seasonality and category barely matter.

## What was tried (`experiments/`)
`python -m experiments.run_experiments` and `python -m experiments.tune_finalists` reproduce the search. Results are in `reports/experiments_all.csv` and `reports/experiments_stage2.csv`. Every option was selected on walk-forward scores, never on the holdout. All runs use the leak-free data. One labelled reference row shows the leaky version: a single forest scores 7.45 RMSE with the copies left in and 8.38 without.

| Area | Tried | Outcome |
|---|---|---|
| Competitor features | dollar gaps, **log ratios**, min/mean competitor, **competitor's own monthly move** | ratios + moves best (moves: bootstrap P = 0.94 RMSE, 0.999 MAE vs no moves) |
| Extra features | own-price history and mean reversion, last month's demand, calendar counts, listing attributes, competitor review scores, all combined | small or negative effects; "all combined" overfit |
| Rows | drop vs keep months after a gap (with a gap-length feature) | about the same; dropping kept "last month" meaningful |
| Target | dollar change, % change, **log ratio**; with and without 2% clipping | log ratio + clipping best |
| Models | linear, ridge, Huber, random forest variants, MAE-loss forest, extra trees, gradient boosting (Huber / MAE loss), hist-GB, shrinkage toward zero, **hurdle**, averaged ensembles | hurdle best; extra trees on log ratios close second; no model beat persistence on MAE |

## Quick start

**Docker** (no Python setup needed):
```bash
docker compose up app                # dashboard at http://localhost:8501
docker compose run --rm train        # retrain in the pinned environment; writes ./artifacts/
```
Or without compose: `docker build -t price-optimizer .` then `docker run --rm -p 8501:8501 price-optimizer`.

**Local Python 3.12:**
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                          # tests, including the leakage guards
python -m src.train             # optional: retrains model.pkl and reports/metrics.json
streamlit run app.py
```
`model.pkl` must be loaded with the same scikit-learn version that saved it (pinned in `requirements.txt`). After changing versions, retrain. For the notebooks: `pip install -r requirements-notebooks.txt`.

## Engineering
* **Tests** (`tests/`, pytest):
  * **Leakage guard:** if we had charged a different price this month, no feature may change. A companion test checks the guard fails on the old leaky pipeline.
  * **Train/serve parity:** the dashboard path and the training path build identical features for the same product-month.
  * **Model contract:** probability bounds, positive prices, the dollar conversion, and determinism.
  * **SHAP additivity:** the contributions sum to the prediction.
  * **Out-of-range warnings:** dates and prices outside the training range are flagged.
  * **Dashboard:** an end-to-end smoke test using Streamlit's `AppTest`.
* **CI** (`.github/workflows/ci.yml`): on every push and pull request it lints with `ruff`, runs the tests, retrains from scratch and checks the walk-forward metrics in `reports/metrics.json` are reproduced. It then builds the Docker image and waits for the container's health check.
* **Container:** `python:3.12-slim` with pinned dependencies, running as a non-root user with a health check. An allow-list `.dockerignore` ships only the app, the model, the training code and the raw data.

## Repository structure
```text
├── data/
│   └── retail_price.csv              # Raw dataset
├── experiments/
│   ├── run_experiments.py            # Feature / model / target search (walk-forward)
│   └── tune_finalists.py             # Tuning, seed stability, paired bootstrap
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory data analysis
│   └── 04_interpretation.ipynb       # SHAP + permutation importance for the deployed model
├── reports/                          # metrics.json, experiment results, interpretation plots
├── src/
│   ├── features.py                   # Single source of truth for features (train + inference)
│   ├── model.py                      # HurdlePriceModel
│   ├── train.py                      # Tuning, walk-forward + holdout evaluation; writes model.pkl
│   └── predict.py                    # Inference, SHAP, out-of-range input warnings
├── tests/                            # pytest: leakage guards, parity, model, inference, dashboard
├── .github/workflows/ci.yml          # Lint, tests, reproducibility check, Docker build + health check
├── app.py                            # Streamlit dashboard
├── model.pkl                         # Model bundle (model + feature list + SHAP background + metadata)
├── Dockerfile / docker-compose.yml   # Container for the dashboard and for retraining
├── pyproject.toml                    # pytest + ruff config
├── requirements.txt                  # Runtime (pinned)
├── requirements-dev.txt              # + pytest, ruff
└── requirements-notebooks.txt
```

## Limitations
* **Small data:** 52 products and 19 months. The holdout is only 75 rows.
* **Weak signal:** the model beats "no change" on RMSE but only ties it on MAE. Use its output as a signal, not an automatic price.
* **Large moves are under-predicted.** The model is deliberately cautious because about half of months have no change.
* **Copy detection is an assumption.** Competitor slots are flagged as copies by an exact freight match with our own row. That matches every price copy in this data, but it is a property of this dataset, not a general rule.
* **Trees can't extrapolate.** Prices or dates outside the training range trigger a warning in the app.
* **It imitates, it doesn't optimize.** The model predicts what this retailer *historically did*, not the profit-maximizing price. There is no demand or margin model.
