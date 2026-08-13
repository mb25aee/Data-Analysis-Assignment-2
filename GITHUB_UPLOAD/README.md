# City Distribution Zone Power Forecasting

A reproducible time series pipeline that models and forecasts electricity demand for a city distribution zone, and asks whether increasingly complex models actually improve on simple benchmarks.

The study uses the **Power Consumption of Tetouan City** dataset from the UCI repository. Four model classes are compared on identical test data: simple benchmarks, SARIMA and SARIMAX, a feature based gradient booster, and the **Chronos** time series foundation model.

---

## Project aim

Forecast zone level electricity demand 24 hours ahead and judge whether the extra machinery of each successive model pays for itself.

The questions the study answers:

1. How well do simple benchmark models forecast distribution zone demand?
2. Does a SARIMAX model improve on the benchmark forecasts?
3. Do weather and time based covariates improve forecast accuracy?
4. Does a feature based machine learning model such as XGBoost improve performance?
5. Does a foundation model such as Chronos provide any additional benefit?
6. Which model would suit a practical distribution network planning system?

---

## Dataset

**Source:** <https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip>

The file records a full calendar year, 2017, of ten minute readings from the distribution network of Tetouan in northern Morocco. The network is split across three supply zones; this study forecasts **Zone 1**, which accounts for roughly 45% of the city's consumption.

The target variable is:

```text
Zone 1 Power Consumption
```

Alongside it the file carries local weather and two further zones:

```text
Temperature
Humidity
Wind Speed
general diffuse flows      solar irradiance measures
diffuse flows
Zone 2 Power Consumption
Zone 3 Power Consumption
```

What distinguishes this dataset from a single building or plant is aggregation. A distribution zone pools tens of thousands of customers, so the series is smooth and strongly weather driven rather than spiky and event driven. That property runs through every result in the study.

The pipeline downloads the archive to `data/raw/` and writes the modelling table to `data/processed/city_power_hourly.csv`.

---

## Forecasting task

```text
Forecast Zone 1 electricity demand over the next 24 hours.
```

The ten minute readings are averaged to **hourly means**, which puts the daily seasonal period at 24 rather than 144 and makes an exhaustive SARIMA order search affordable:

```python
horizon = 24            # 24 hours ahead
test_steps = 14 * 24    # final 14 days held out = 336 hours
```

**Evaluation design.** The final 14 days form the test period, scored as **14 consecutive 24 hour forecasts** using a rolling origin. At each origin a model sees every observation up to that point and predicts the next 24 hours, after which the origin moves forward one day. That satisfies both requirements at once: the horizon is genuinely 24 hours, and the comparison runs over a full fortnight rather than one lucky day. Concatenating the blocks gives the 336 row forecast table in `outputs/forecasts/all_forecasts.csv`.

---

## Models

### 1. Benchmark models

```text
Mean forecast
Naive forecast
Daily seasonal naive forecast     (same hour yesterday, lag 24)
Weekly seasonal naive forecast    (same hour last week, lag 168)
Drift forecast
Hour of week mean                 (extra: four week average of the same hour of week)
```

### 2. SARIMA and SARIMAX

Stationarity is assessed with **ADF and KPSS** on the level, the first difference and the seasonal difference. Orders are then chosen by an **exhaustive AIC search over p ∈ [0, 6], d ∈ [0, 2], q ∈ [0, 6]**, which is 147 fits, holding one seasonal difference in place so the daily cycle cannot masquerade as non stationarity. A second, smaller grid searches the seasonal orders at m = 24 around the winner. Selection is restricted to fits whose optimiser converged, since a likelihood evaluated where the optimiser was still moving is not a number worth ranking.

The state space models are estimated on the most recent 180 days of the training data rather than the whole year, which keeps the exhaustive search tractable.

Two variants are reported:

```text
sarima         target only        a true forecast
sarimax_exog   with exogenous     a conditional forecast, see Data leakage
```

### 3. Feature based model

**XGBoost**, fitted on the raw consumption scale. Hourly zone demand is close to symmetric, with a skewness near 0.2, so a log transform is not applied; applying one would push the series into a left skew and make matters worse.

The feature table contains:

```text
Lagged consumption                lags 24 ... 168
Rolling means, standard deviations, minima and maxima, all computed on shift(24)
Hour of day features              raw, plus two sine and cosine harmonics
Day of week features
Weekend indicator
Lagged temperature, humidity, wind speed and solar irradiance
```

Two information sets are fitted separately:

```text
feature_model               operational  only what is known at the forecast origin
feature_model_conditional   conditional  also uses realised weather and the other two zones
```

A nested **ablation study** adds one feature family at a time so the report can say which groups actually help.

### 4. Foundation model

**Chronos-Bolt** (`amazon/chronos-bolt-small`), applied **zero shot**: no parameter is updated on the Tetouan data. At each origin it receives the last 512 hourly values and returns quantiles for the next 24 hours.

Chronos-Bolt is univariate, so a second variant combines its median with calendar terms in a ridge regression fitted only on training period origins, which tests whether covariates would help it.

---

## Repository structure

```text
city-power-forecasting/
│
├── README.md
├── requirements.txt
├── environment.yml
├── pytest.ini
├── .gitignore
│
├── data/
│   ├── raw/                    downloaded archive (git ignored)
│   ├── interim/
│   └── processed/              city_power_hourly.csv
│
├── notebooks/
│   └── 00_full_analysis.ipynb  the whole study, end to end
│
├── src/
│   └── city_power/
│       ├── config.py           paths, horizon, search space, plot style
│       ├── data.py             download, hourly aggregation, splits
│       ├── features.py         time, lag, rolling and covariate features
│       ├── evaluation.py       MAE, RMSE, MASE, Bias, sMAPE, Diebold and Mariano
│       ├── plotting.py         every figure in the report
│       ├── pipeline.py         end to end orchestration
│       └── models/
│           ├── benchmarks.py
│           ├── sarimax.py
│           ├── feature_models.py
│           └── foundation.py
│
├── scripts/
│   ├── download_data.py
│   ├── run_pipeline.py
│   ├── evaluate_models.py
│   ├── make_figures.py
│   └── build_report.py
│
├── outputs/
│   ├── figures/
│   ├── forecasts/
│   ├── metrics/
│   └── model_objects/          fitted models (git ignored, large)
│
├── reports/
│   ├── report.md
│   ├── report.docx
│   ├── report.pdf
│   └── figures/
│
└── tests/
    ├── test_data.py
    ├── test_features.py
    ├── test_evaluation.py
    └── test_benchmarks.py
```

---

## Installation

Create a Python environment (Python 3.10 or newer).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS and Linux
pip install -r requirements.txt
```

On a machine without a GPU, install torch from the CPU index first because the wheel is much smaller:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The pipeline degrades gracefully. Without `xgboost` it falls back to scikit-learn's `HistGradientBoostingRegressor`, and without `torch` and `chronos-forecasting` it says so loudly and substitutes a seasonal naive forecast rather than quietly reporting a fake foundation model result.

---

## Running the pipeline

```bash
python scripts/download_data.py     # optional, run_pipeline.py does this too
python scripts/run_pipeline.py
```

The pipeline downloads the data, aggregates it to hourly, produces the exploratory figures and stationarity tests, builds the feature table, splits the data, fits every model, evaluates them, runs the significance tests, and saves the forecasts, metrics and plots.

Useful flags:

```bash
python scripts/run_pipeline.py --fast            # reuse the stored SARIMA order, skipping 147 fits
python scripts/run_pipeline.py --no-foundation   # skip Chronos
python scripts/run_pipeline.py --model hgb       # use HistGradientBoosting instead of XGBoost
```

Re-scoring without refitting, restyling figures without refitting, and rebuilding the report:

```bash
python scripts/evaluate_models.py
python scripts/make_figures.py
python scripts/build_report.py
```

**Runtime.** A full run takes roughly forty minutes to an hour, almost all of it the 147 model AIC search. That search is cached in `outputs/metrics/sarima_grid_stage1.csv` and the fitted models in `outputs/model_objects/`, so later runs reuse both. With `--fast` the pipeline finishes in a few minutes.

---

## Outputs

```text
outputs/forecasts/all_forecasts.csv     actuals and every model forecast
outputs/metrics/model_comparison.csv    model, MAE, RMSE, MASE, Bias, sMAPE, skill
outputs/metrics/stationarity_tests.csv  ADF and KPSS on the level and differences
outputs/metrics/sarima_grid_stage1.csv  all 147 fits with AIC, BIC and convergence
outputs/metrics/sarima_grid_stage2.csv  seasonal order search
outputs/metrics/feature_ablation.csv    accuracy as feature families are added
outputs/metrics/feature_importance.csv  per feature and per group importance
outputs/metrics/errors_by_horizon.csv   MAE at each lead time from 1 to 24 hours
outputs/metrics/errors_by_hour_of_day.csv
outputs/metrics/diebold_mariano.csv     significance tests against the best benchmark
outputs/metrics/run_summary.json        every headline number in one file
```

Figures are written to `outputs/figures/` and mirrored into `reports/figures/`.

---

## Evaluation metrics

```text
MAE     mean absolute error in kW, the headline metric
RMSE    penalises the largest misses more heavily
MASE    MAE scaled by the in sample daily seasonal naive error; below 1 beats it
Bias    mean(forecast - actual), showing systematic over or under forecasting
sMAPE   scale free, and directly comparable across the three supply zones
```

Every model is compared against **the strongest benchmark**, not merely against the other complex models, and a **Diebold and Mariano test** reports whether each difference is statistically distinguishable from zero. Errors are also broken down by lead time and by hour of day.

---

## Data leakage

The following rules are enforced in code rather than merely described:

```text
Target lags are all >= 24 hours, and rolling statistics are computed on shift(24)
Rolling features are shifted before rolling, never after
No scaler or model is fitted on data from the test period
Benchmarks receive only the history before their own forecast origin
SARIMAX extends its state with observed data through append(refit=False), so parameters never see test data
The Chronos adaptation layer is fitted on training period origins only
Model selection uses AIC on the training data, not test set accuracy
```

**Covariate availability.** Hour of day, day of week and the weekend flag are known arbitrarily far in advance. Temperature, humidity, wind speed and solar irradiance are *not* known at the forecast origin in a real operational system, and neither are the readings from Zones 2 and 3, which are metered at the same instant as the target. Where realised values are used the model is labelled **conditional** (`sarimax_exog`, `feature_model_conditional`) and reported separately from the true forecasts (`sarima`, `feature_model`). The operational models instead use lagged weather readings, which genuinely are available.

---

## Report

`reports/report.md`, with generated `report.docx` and `report.pdf`, contains the full write up: introduction, data and preprocessing, exploratory analysis, forecasting design, each model class in turn, results and error analysis, answers to the assignment questions, limitations and conclusion.

---

## Tests

```bash
pytest
```

The suite covers the properties that matter most:

```text
forecast lengths match the test period
MASE is zero for a perfect forecast and about one for a seasonal naive forecast
lag and rolling features never use future target values, verified by a corruption test
benchmarks never look past their own forecast origin
the processed dataset has no missing target values and a regular hourly index
the rolling origin blocks tile the test period exactly
```

---

## References

- Salam, A. and El Hibaoui, A. (2018) 'Comparison of machine learning algorithms for the power consumption prediction: a case study of Tetouan city', *6th International Renewable and Sustainable Energy Conference*.
- Hyndman, R. J. and Athanasopoulos, G. (2021) *Forecasting: principles and practice*. 3rd edn. Melbourne: OTexts.
- Hyndman, R. J. and Koehler, A. B. (2006) 'Another look at measures of forecast accuracy', *International Journal of Forecasting*, 22(4), pp. 679 to 688.
- Ansari, A. F. et al. (2024) 'Chronos: learning the language of time series', *Transactions on Machine Learning Research*.
- Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', *KDD '16*.
- Diebold, F. X. and Mariano, R. S. (1995) 'Comparing predictive accuracy', *Journal of Business and Economic Statistics*, 13(3), pp. 253 to 263.
