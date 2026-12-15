# Market Regime Detection & Forecasting

**Can we tell when the market is calm, turbulent or panicking, and see the change coming a week ahead?**

This project uses 22 years of weekly cross-asset data (stocks, bonds, gold, volatility and the yield curve) to do two things:

1. **Find market regimes without labels**, using k-means and Gaussian mixture clustering.
2. **Forecast next week's regime**, using logistic regression, a random forest and a PyTorch neural network, tested out-of-sample on 2022–2026 against simple baselines.

**Stack:** Python · pandas · scikit-learn · PyTorch · matplotlib · yfinance / FRED data

![SPY price with the VIX underneath](report/fig_eda.png)

---

## Key findings

### 1. The market has three regimes, and they differ in risk more than in return

Clustering on 8 risk features found three regimes. The models were fitted on 2005–2017 data only.

| Regime | Share of weeks | Avg VIX | SPY volatility (ann.) | SPY drawdown | Stock–bond corr. |
|---|---|---|---|---|---|
| **Calm** | 46% | 13.0 | 9% | −1% | −0.17 |
| **Turbulent** | 47% | 20.5 | 17% | −6% | −0.52 |
| **Panicked** | 7% | 45.0 | 46% | −33% | −0.50 |

- Average weekly returns in calm and turbulent weeks are almost the same (+0.3% vs +0.2%). What separates them is volatility and how assets move together, not direction.
- **The regimes match real crises without being told about them.** Sep 2008–Mar 2009 is labelled 93% *panicked*, Feb–Apr 2020 (COVID) 67% *panicked*, and 96% of 2022 (rate-hike selloff) is *non-calm*.
- In the test period, the only *panicked* weeks are 11–25 April 2025 (the tariff shock), which the model fitted on pre-2018 data picked up.

### 2. Forecasting the turn is hard, and the honest baseline is tough to beat

Results on the held-out test set (2022 onward, 255 weeks, evaluated once). The 95% confidence intervals come from an 8-week block bootstrap (2,000 resamples).

| Model | Accuracy | Macro-F1 [95% CI] | Calm→stressed turns caught | False alarms |
|---|---|---|---|---|
| Persistence (next week = this week) | **0.914** | **0.821** [0.59, 0.94] | 0 / 10 | 0.0% |
| VIX threshold rule | 0.812 | 0.744 [0.52, 0.88] | 4 / 10 | 13.8% |
| Logistic regression | 0.894 | 0.638 [0.55, 0.83] | 1 / 10 | 0.6% |
| **Random forest** | 0.894 | 0.754 [0.57, 0.93] | **4 / 10** | **6.6%** |
| MLP (PyTorch) | 0.859 | 0.653 [0.55, 0.77] | 3 / 10 | 5.4% |

**What this means:**

- **Regimes are sticky.** "Next week looks like this week" is right 91% of the time, but by design it never predicts a change, and a change is exactly what a risk manager needs to know about.
- **The random forest is the most useful model.** It catches as many calm→stressed transitions as the VIX rule (4 of 10) with **about half the false alarms** (6.6% vs 13.8%), while keeping 89% accuracy. The drop in false alarms is statistically significant: the bootstrap 95% CI of the difference is −14.2 to −0.6 percentage points (`report/table_diffs.csv`).
- **There is no false precision.** With only 10 transitions in the test period the confidence intervals are wide, and no model is *significantly* better than persistence on macro-F1. The README reports that rather than an inflated win.

### 3. Design decisions that mattered

- **No look-ahead.** The data is split by time (train to 2017, validation 2018–21, test 2022+). Scalers, PCA and clustering are fitted only on training weeks, and the test set is used once.
- **The current regime is deliberately left out as an input.** When it was included, the models copied it 98–99.6% of the time and caught **zero** transitions. Taking it out makes the models forecast from market conditions, not from the previous label.
- **Metrics fit the problem.** Accuracy alone rewards doing nothing, so models were tuned on macro-F1 and judged on *transition recall* and *false-alarm rate* (`src/evaluate.py`).
- **Class imbalance.** Panicked weeks are about 7% of the data, so class-balanced weights are used in all three models, including a hand-weighted cross-entropy loss for the MLP.
- **Reproducibility.** One seed (`src/config.py`) sets NumPy, PyTorch and scikit-learn, and the data is frozen at 2026-11-27.

---

## Pipeline

```
data/raw/  ──►  01_data.ipynb  ──►  data/features.csv     (13 weekly features, 1,137 weeks)
                02_regimes.ipynb ─►  data/regimes.csv      (k-means + GMM labels, GMM probabilities)
                03_predict.ipynb ─►  data/predictions_test.csv, report/table_*.csv, report/fig_*.pdf
```

**Features (weekly, from 20- and 60-day trailing windows):** returns and realized volatility for SPY, TLT and GLD; SPY–TLT and SPY–GLD rolling correlations; VIX level and weekly change; 10Y–2Y Treasury spread and change; SPY drawdown from its peak.

| Notebook | What it does |
|---|---|
| `notebooks/01_data.ipynb` | Downloads prices (SPY, TLT, GLD, VIX) and the 10Y–2Y spread, then builds the weekly feature set |
| `notebooks/02_regimes.ipynb` | k-means vs GMM, choice of *k* (silhouette, BIC), regime profiles, PCA view, crisis sanity checks |
| `notebooks/03_predict.ipynb` | LR / RF / MLP tuning on validation, baselines, final test, confusion matrices, permutation importance |
| `notebooks/04_significance.py` | Bootstrap CIs of model-minus-baseline differences (`report/table_diffs.csv`) |
| `src/evaluate.py` | Transition recall, false-alarm rate, macro-F1 and the block bootstrap for confidence intervals |

Figures are in `report/`: regime timeline, PCA projection, confusion matrices and feature importance.

## Run it

```bash
pip install numpy pandas scikit-learn torch matplotlib yfinance
jupyter notebook notebooks/
```

Run the notebooks in order (01 → 02 → 03). The processed CSVs are committed, so 02 and 03 run without downloading anything.

## Limitations

- Regime labels use trailing windows, so they lag shocks by about a week.
- The stock–bond correlation turned positive after 2022, so that feature signals stress differently in the test years than in training.
- Silhouette scores favour *k* = 2. The calm/turbulent boundary is soft, and k-means and GMM agree on 79% of weeks.
- The test period has only 10 calm→stressed transitions and 3 panicked weeks, so the transition metrics are noisy.

## Team

Group project for the DS9000 course. Contributions:

- **Matteo Pontoni**: regime prediction models (logistic regression, random forest, PyTorch MLP), baselines, tuning and test evaluation (`03_predict.ipynb`)
- **Martin Todev**: regime clustering and figures (`02_regimes.ipynb`)
- **Ahmed Safi**: evaluation metrics, block bootstrap and significance analysis (`src/evaluate.py`, `04_significance.py`)
- Data pipeline and EDA (`01_data.ipynb`)
