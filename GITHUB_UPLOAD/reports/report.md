# Forecasting Electricity Demand for a City Distribution Zone

### Benchmark, SARIMAX, feature based and foundation models compared

**Dataset:** Power Consumption of Tetouan City (Salam and El Hibaoui, 2018)

---

## 1. Introduction

Distribution network operators have to know tomorrow's demand before it arrives. Generation is scheduled, imports contracted and reserve held a day ahead of the electricity actually being used, and the forecast underpinning those decisions is made for a supply zone rather than for any one customer.

That aggregation changes the problem completely. A single house switches a kettle on and the load doubles; a zone serving tens of thousands of customers averages all of that away, and what remains is routine and weather. This report forecasts one such zone 24 hours ahead and sets four families of model against each other on identical test data: simple benchmarks, SARIMA and SARIMAX with orders chosen by an exhaustive AIC search, a feature based gradient booster, and a pretrained foundation model used without any training on this network. Accuracy is only half the question; the other half is whether the extra machinery pays for itself.

## 2. Data and preprocessing

The data come from the distribution network of Tetouan, a city of roughly 550,000 people in northern Morocco. Readings were taken every ten minutes through the whole of 2017, giving 52,416 rows, and the network is metered across three supply zones. This study forecasts Zone 1, which accounts for 45.4% of the city total and is the largest of the three.

The file is remarkably clean: no duplicated timestamps, no gaps in the ten minute grid, and not a single missing value in any column. That is rare enough to state, because it means every decision below is a modelling choice rather than a repair.

The readings are averaged to hourly means, which puts the daily seasonal period at 24 rather than 144 and makes an exhaustive SARIMA order search affordable. Aggregation leaves 8,736 hourly observations.

The target is not transformed. Hourly zone demand has a skewness of 0.21, close enough to symmetric that a log transform does harm rather than good: applying one pushes the skewness to negative 0.16. That is worth flagging because it is not the default. Household and industrial series in this family of studies are strongly right skewed and do benefit from the log scale; a city aggregate does not, and treating the transform as a habit would have cost accuracy here.

Demand ranges from 14,329 to 51,844 kW with a mean of 32,345 kW.

## 3. Exploratory analysis

![Hourly demand for Zone 1: full year, the 14 day test period, and the marginal distribution.](figures/eda_series_overview.png)

The series looks nothing like a household load trace. There are no spikes, no idle hours and no sudden switching, only a smooth wave repeating every day on a slow seasonal swell that peaks in summer when air conditioning runs.

![Mean demand by hour of day, day of week and month.](figures/eda_seasonal_profiles.png)

Demand bottoms out near 26,300 kW at two in the morning, climbs to 35,100 kW by noon, and peaks at 42,200 kW at nine in the evening as lighting and cooking arrive on top of the working day. The important number is the ratio between peak and trough, only 1.6. A single household in this family of studies swings by a factor of four and an industrial plant by eight; here the quietest hour of the night still draws 62% of the busiest hour of the evening, and everything that follows is a consequence of that.

An STL decomposition at period 24 confirms it: daily seasonal strength 0.978, trend strength 0.343. A seasonal strength that close to one means almost the entire variance is a repeating daily pattern, and any model capturing that cycle should do well.

Stationarity was assessed with two tests whose nulls run in opposite directions.

| Series | ADF stat | ADF p | KPSS stat | KPSS p | Conclusion |
|---|---|---|---|---|---|
| Level | −4.45 | 0.0002 | 3.389 | 0.01 | tests disagree |
| First difference | −21.62 | < 0.001 | 0.035 | > 0.10 | stationary |
| Seasonal difference (24) | −18.33 | < 0.001 | 0.062 | > 0.10 | stationary |

The two disagree on the level series. That combination usually points to a slowly varying level rather than a random walk, and here the cause is visible: the annual weather cycle moves mean demand up through the summer and back down, which a unit root test will not see but a test of level constancy certainly will. Either difference resolves it. None of the weather columns correlates strongly with demand on its own, which does not mean weather is irrelevant, only that no single covariate will carry a model.

## 4. Forecasting design

| Element | Choice |
|---|---|
| Target and horizon | Zone 1 demand in kW, 24 hours ahead |
| Train and test | 8,400 hours, then the final 336 hours |
| Evaluation | rolling origin: 14 successive 24 hour forecasts |
| Metrics | MAE, RMSE, MASE, Bias, sMAPE |

The brief asks for a 24 hour horizon and also for the last fortnight as the test period, and a rolling origin evaluation resolves the tension. The test period is cut into 14 consecutive daily blocks; at each origin a model sees everything up to that point and predicts the next 24 hours, then the origin moves forward a day. Stitching the blocks together recovers the full test period, and no forecast is ever more than 24 hours ahead of the data behind it. A single 24 hour forecast would rest on one arbitrary day, and the ranking would then be mostly luck. MASE leads because it is scale free, with values below one beating a seasonal naive rule.

The state space models are estimated on the most recent 180 days of the training data, which keeps the exhaustive search tractable; the window ends where the test period begins, so appending the test blocks stays valid.

## 5. Benchmark models

| Model | MAE (kW) | RMSE (kW) | MASE | Bias (kW) |
|---|---|---|---|---|
| Hour of week mean | 532.7 | 681.5 | 0.419 | −203 |
| Seasonal naive, weekly | 535.3 | 705.2 | 0.421 | −5 |
| Seasonal naive, daily | 1,019.8 | 1,586.9 | 0.802 | +44 |
| Naive | 5,399.0 | 6,306.9 | 4.245 | +370 |
| Drift | 5,398.9 | 6,306.8 | 4.245 | +370 |
| Mean | 5,860.9 | 7,009.8 | 4.608 | +3,205 |

The weekly seasonal naive wins among the five required benchmarks, and it wins by a wide margin. Repeating the same hour from last week gives an MAE of 535 kW; repeating yesterday gives 1,020 kW, almost twice as much. That ordering is the reverse of what a household or a plant produces, and the reason is the working calendar. A Tuesday looks like the previous Tuesday, but a Sunday looks nothing like the Saturday before it, so a rule that ignores which day it is pays for that mistake twice a week.

Naive and drift fail catastrophically, at more than eight times the error of the weekly rule. Both anchor on the last observed value, which on a series with a 16,000 kW daily swing is close to useless. The mean forecast is worse still at MASE 4.6, with an enormous positive bias because the December test fortnight sits well below the annual average. The extra hour of week mean benchmark edges ahead of the weekly naive at 532.7 kW, a gap of under 3 kW on a series averaging 32,000, so for practical purposes they are the same rule. The bar the complex models must clear is therefore 532 kW, set by an average of four numbers.

## 6. SARIMA and SARIMAX

### 6.1 Order selection

All 147 combinations of p in [0,6], d in [0,2] and q in [0,6] were fitted and ranked by AIC, holding one seasonal difference in place so the daily cycle could not masquerade as non stationarity. Selection was restricted to fits whose optimiser converged, since a likelihood evaluated at a point the optimiser was still moving away from is not a number worth ranking.

The best converged specification is ARIMA(5,1,6) with an AIC of 69,266.9. The AIC surface here is not flat. The nearest simpler alternatives sit 79 to 87 units above the minimum, which on a criterion of roughly 69,300 is a real difference rather than noise, so no parsimony argument was available and the search result was taken as it stood.

The seasonal search was deliberately restricted to P equals zero, leaving the two specifications (0,1,0) and (0,1,1) at period 24. This is a stated limitation rather than a silent one. A seasonal autoregressive term at a period of 24 adds 24 states to the state vector, and combined with a non seasonal order of (5,1,6) each fit takes tens of minutes; restricting the search made the study tractable. The seasonal moving average term, the classic airline model structure, is retained, and the search chose it.

### 6.2 Fit and residual diagnostics

The selected model is SARIMA(5,1,6)(0,1,1) at period 24, with 13 parameters, log likelihood of −33,932.1, AIC 67,890.2 and BIC 67,972.9.

![SARIMA residual diagnostics: time plot, ACF, distribution and normal Q Q plot.](figures/residual_diagnostics.png)

The residual diagnostics are poor, and they are the most informative output in this section because they explain the forecast results that follow. Ljung and Box rejects white noise emphatically at both lag 24 and lag 48, with p values of 0.000, so structure remains that the model has not captured. Worse, the residual distribution is pathological: skewness of −9.89 and excess kurtosis of 350.6. A kurtosis in the hundreds means the variance is dominated by a handful of enormous residuals, and the strong negative skew says they sit overwhelmingly on one side. The reading is that the model handles the ordinary daily cycle adequately and then fails catastrophically on a few hours where demand behaved unlike anything in the estimation window. Because the parameters are fitted by maximum likelihood under a Gaussian assumption, those few hours pull the estimates around far more than their number warrants.

### 6.3 Forecasts, intervals and exogenous variables

![24 hour ahead forecasts from the final origin, with the SARIMA 95% prediction interval.](figures/final_24h_forecast.png)

SARIMA reaches MAE 1,135.7 kW and MASE 0.893. That is a poor result. It is more than twice the error of the weekly seasonal naive, and worse even than the daily seasonal naive, which is the weakest of the two seasonal rules. A thirteen parameter state space model chosen by an exhaustive search over 147 candidates has been beaten by repeating last week's numbers.

The prediction intervals tell the same story from another angle. Empirical coverage of the nominal 95% interval is 98.2%, so the intervals are too wide. That is exactly what the residual diagnostics predict: the variance estimate is inflated by the extreme residuals, so the model reports far more uncertainty about ordinary hours than it should.

Adding exogenous regressors changes essentially nothing. With temperature, humidity, wind speed and the calendar harmonics included, MAE moves from 1,135.73 to 1,135.69, a difference of four hundredths of a kilowatt on a series averaging 32,000. The weather block is redundant once the target's own history is in the model.

## 7. Feature based model

### 7.1 Features and the leakage rule

With a 24 hour horizon, a feature attached to time *t* may use target values only from *t* minus 24 or earlier. Every target lag is therefore at least 24, and every rolling statistic is computed after a shift of 24:

```python
data["lag_24"]       = data["zone1"].shift(24)
data["roll_mean_24"] = data["zone1"].shift(24).rolling(24).mean()
```

One fitted model then covers every lead time from one to twenty four hours, making it a direct multi step forecaster. The rule is enforced rather than asserted: `tests/test_features.py` corrupts the target after a cut off and checks the feature rows for the next 24 hours have not moved. Two information sets were fitted separately. The operational set of 61 features uses calendar variables, target lags, rolling statistics and lagged weather, all available at the origin. The conditional set of 68 adds realised weather at the predicted timestamp and the readings from Zones 2 and 3, which are metered at the same instant as the target.

### 7.2 Results and the feature ablation

The operational model reaches MAE 468.1 kW and MASE 0.368, the best result in the study. The conditional model reaches 494.0 kW, which is worse.

That ordering deserves a moment. Perfect knowledge of the weather, and of what the neighbouring zones drew at the same instant, made the forecasts less accurate rather than more. The mechanism is straightforward: those columns carry little independent information about Zone 1 beyond what its own recent history already encodes, so they mostly supply the booster with further ways to fit training noise.

A nested ablation makes the point precisely.

| Feature set | Features | MAE (kW) | MASE |
|---|---|---|---|
| Calendar only | 9 | 3,567.7 | 2.805 |
| Plus target lags | 21 | 494.1 | 0.388 |
| Plus rolling statistics | 47 | 505.6 | 0.398 |
| Plus lagged weather | 61 | 468.1 | 0.368 |
| Plus realised weather and other zones | 68 | 494.0 | 0.388 |

Calendar variables alone are almost useless at MASE 2.805. Adding target lags transforms the model, cutting MAE from 3,568 to 494. Rolling statistics then make it slightly worse, lagged weather recovers that and a little more, and realised weather gives the gain back.

This is the reverse of what a household study shows, where calendar features carry most of the signal. The explanation is the level: a city zone has a strong daily shape but its *level* drifts with the season, and calendar variables cannot know whether this particular week is a warm one. The target's own recent values can. Feature importance agrees, with rolling statistics at 0.758 of the total, target lags 0.214, calendar 0.015 and lagged weather 0.014.

## 8. Foundation model

The foundation model is Chronos Bolt (`amazon/chronos-bolt-small`), described by Ansari et al. (2024), a T5 style encoder decoder pretrained on a large collection of real and synthetic series. It is used zero shot, so no parameter is updated on the Tetouan data: at each of the fourteen origins it receives the previous 512 hourly values and returns quantiles for the next 24 hours. It is also univariate, and never sees temperature, humidity or the calendar. To test whether covariates would help, a second variant combines its median with calendar terms in a ridge regression estimated only on training period origins.

| Variant | MAE (kW) | RMSE (kW) | MASE | Bias (kW) |
|---|---|---|---|---|
| Chronos, zero shot | 518.5 | 697.9 | 0.408 | +142 |
| Chronos plus calendar adaptation | 503.7 | 656.0 | 0.396 | −69 |

Zero shot Chronos beats every benchmark and both SARIMA variants without having been fitted to this network at all. Adding the calendar adaptation improves it further, the opposite of what the same experiment showed on a household series, and it makes sense here: the model sees only 512 hours of context, roughly three weeks, which is not quite enough to pin down a weekly pattern that calendar terms supply directly. Its 10 to 90 band covers 92.6% of realised values against a nominal 80%, so like SARIMA it is over cautious, though far less dramatically.

## 9. Results and error analysis

| Model | MAE (kW) | RMSE (kW) | MASE | Bias (kW) | sMAPE (%) | Skill vs benchmark |
|---|---|---|---|---|---|---|
| XGBoost, operational | 468.1 | 631.2 | 0.368 | +41 | 1.61 | +12.6% |
| XGBoost, conditional | 494.0 | 666.9 | 0.388 | +80 | 1.70 | +7.7% |
| Chronos plus calendar | 503.7 | 656.0 | 0.396 | −69 | 1.77 | +5.9% |
| Chronos, zero shot | 518.5 | 697.9 | 0.408 | +142 | 1.81 | +3.1% |
| Hour of week mean | 532.7 | 681.5 | 0.419 | −203 | 1.85 | +0.5% |
| Seasonal naive, weekly | 535.3 | 705.2 | 0.421 | −5 | 1.87 | 0.0% |
| Seasonal naive, daily | 1,019.8 | 1,586.9 | 0.802 | +44 | 3.60 | −90.5% |
| SARIMAX with exogenous | 1,135.7 | 1,491.1 | 0.893 | −34 | 3.96 | −112.1% |
| SARIMA | 1,135.7 | 1,491.2 | 0.893 | −34 | 3.96 | −112.2% |
| Drift | 5,398.9 | 6,306.8 | 4.245 | +370 | 18.66 | −908.5% |
| Naive | 5,399.0 | 6,306.9 | 4.245 | +370 | 18.66 | −908.5% |
| Mean | 5,860.9 | 7,009.8 | 4.608 | +3,205 | 20.05 | −994.8% |

![Actual against forecast, one panel per model, over the 14 day test period.](figures/forecast_panels.png)

Two things stand out. The top of the table is tightly packed: five models sit between MASE 0.368 and 0.421, and they include a 61 feature gradient booster, a foundation model that never saw this data, and a four week average. The bottom is not close at all, with naive and drift ten times worse. The other striking feature is where SARIMA sits, beaten not only by the machine learning models but by both seasonal naive rules, which traces directly to the residual pathology of section 6. sMAPE for the leading models is under 2%, which is what aggregation buys: the same suite applied to a single household produces sMAPE above 45%.

**Are the differences real?** A Diebold and Mariano test against the strongest required benchmark, corrected for the autocorrelation multi step errors carry by construction, is sobering.

| Model | Mean MAE difference | DM statistic | p value |
|---|---|---|---|
| XGBoost, operational | −67.2 | −2.242 | 0.025 |
| XGBoost, conditional | −41.3 | −1.062 | 0.288 |
| Chronos plus calendar | −31.7 | −0.698 | 0.485 |
| Chronos, zero shot | −16.8 | −0.319 | 0.750 |
| Hour of week mean | −2.6 | −0.076 | 0.939 |
| SARIMA | +600.4 | +5.503 | 0.000 |

Only the operational XGBoost model separates from the weekly seasonal naive at the 5% level. Chronos does not, and neither does the hour of week mean. SARIMA is significantly *worse*, with a p value of 0.000, which is the clearest statement in the study: its underperformance is not a matter of an unlucky fortnight.

![Error diagnostics: by lead time, by hour of day, error distribution, and predicted against actual.](figures/error_diagnostics.png)

The error breakdown needs one caveat. Because the test period covers a whole number of days, all fourteen origins fall at the same clock time, so lead time maps onto the same hour of day and the two left hand panels are the same numbers reordered. Nothing here separates a forecast degrading with horizon from some hours simply being harder. Setting the forecasts against what actually happened, the leading models track the daily wave closely and differ mainly on the evening peak and the transitions either side. That is a different failure mode from the spiky series in this family of studies: here there are no events to miss, and the residual error is a matter of getting the amplitude of a smooth curve slightly wrong.

## 10. Answers to the assignment questions

**1. Which benchmark is strongest, and what does that reveal about the structure of demand?**
The weekly seasonal naive at MASE 0.421, with the hour of week mean effectively tied at 0.419, both beating the daily seasonal naive by a factor of two. The working calendar dominates: a Tuesday resembles the previous Tuesday far more than it resembles Monday, so a rule ignoring the day of the week is wrong twice a week. The collapse of naive and drift to MASE 4.2 confirms there is no short term persistence to exploit; what persists is the pattern, not the level.

**2. Does SARIMAX improve on the strongest seasonal benchmark?**
No, and it is significantly worse: MASE 0.893 against 0.421 for the weekly naive, with the Diebold and Mariano test putting that difference at p equals 0.000. Daily seasonality is present through the seasonal difference and moving average term, but autocorrelation is plainly not captured, since Ljung and Box rejects white noise at both lag 24 and lag 48. The residual skewness of −9.89 and excess kurtosis of 350.6 mean a handful of extreme hours dominate both the parameter estimates and the variance. Exogenous variables change nothing, moving MAE by four hundredths of a kilowatt.

**3. Does the feature based model improve when lag, rolling, time of day and weather variables are added? Which groups are most useful?**
Yes, dramatically, but not through the features one might expect. Calendar variables alone reach only MASE 2.805, worse than every seasonal benchmark, and adding target lags cuts MAE from 3,568 to 494 kW in a single step. Rolling statistics slightly worsen it, lagged weather gives the best result at 468.1 kW, and realised weather gives the gain back. Importance puts rolling statistics at 0.758 and target lags at 0.214 against 0.015 for calendar. The target's own recent history does the work, because only it knows what the seasonal level is this week.

**4. Does the foundation model outperform the simpler models, and is the improvement large enough to justify the complexity?**
Chronos beats every benchmark and both SARIMA variants zero shot at MASE 0.408, and its calendar adapted variant reaches 0.396. But it does not beat the operational XGBoost model, and Diebold and Mariano cannot distinguish it from the weekly seasonal naive at all, with p equals 0.750. Against a margin of 17 kW over a four week average, on a series averaging 32,000 kW, a 200 MB model and a PyTorch runtime are hard to justify. The result is impressive about effort saved rather than accuracy gained.

**5. Which variables would genuinely be known at the forecast origin, and is a forecast using future weather a true or a conditional forecast?**
Only the calendar variables are known indefinitely far ahead. Target lags of 24 hours or more and lagged weather are known at the origin for this horizon, which is why the operational model may use them. Realised temperature, humidity and wind at the predicted timestamp are not, and neither are the Zone 2 and Zone 3 readings metered at the same instant as the target, so any model using them produces a conditional forecast. This report labels `sarima` and `feature_model` true forecasts and `sarimax_exog` and `feature_model_conditional` conditional. The finding is worth stating plainly: perfect future weather made the forecast 26 kW *worse*, so there is no case for buying a weather feed here.

**6. Which model would you recommend for practical use, and why?**

| Criterion | Hour of week mean | XGBoost (operational) | SARIMA | Chronos |
|---|---|---|---|---|
| Accuracy (MASE) | 0.419 | 0.368 | 0.893 | 0.408 |
| Statistically better than benchmark | tied | yes, p = 0.025 | significantly worse | no, p = 0.750 |
| Interpretability | complete | moderate | high | none |
| Uncertainty | empirical quantiles | quantile models | 98.2% coverage, too wide | 92.6% against nominal 80% |
| Deployment | one grouped average | model plus feature pipeline | refit and monitoring | 200 MB, PyTorch |

The operational XGBoost model, and unusually for this family of studies the recommendation is not the simplest option. It is the only model separating from the benchmark statistically, it gives the best accuracy on every metric, and a 12.6% reduction in MAE on a zone this size is a real quantity of reserve capacity. Its feature pipeline is modest, since what matters are lags and rolling statistics of the target itself rather than any external feed. SARIMA should not be deployed here on this evidence, and where a probabilistic forecast is required Chronos is the better route, its quantiles being considerably better calibrated than SARIMA's inflated intervals.

## 11. Discussion and limitations

The study rests on 336 test observations from one zone over one December fortnight, which is not a representative sample of a year in which summer cooling dominates. The top five models sit within 14% of each other and only one separates statistically from the benchmark, so the ranking among them is provisional. The seasonal search was restricted to P equals zero for computational reasons; a seasonal autoregressive term might have improved SARIMA, and its absence is a limitation of this study rather than a finding about the model class. Lead time is confounded with hour of day, and hourly origins, 313 rather than 14, would separate the two effects.

SARIMA's residual pathology deserves follow up this study did not undertake. A skewness of −9.89 and an excess kurtosis of 350.6 point to a small number of extreme hours in the estimation window; identifying and handling them, whether by robust estimation, an outlier dummy or a different window, would be the first thing to try. Reporting the model as beaten by a seasonal naive rule is accurate but incomplete without that diagnosis.

Several extensions follow. Scoring the full predictive distribution with CRPS or pinball loss would suit an operator who cares about reserve rather than point accuracy. Modelling all three zones jointly would test whether they share structure worth pooling. And since the annual cycle is what calendar features cannot see, an explicit temperature forecast, as opposed to the realised temperature tested here, is the covariate most likely to help in operation.

## 12. Conclusion

Electricity demand for a city distribution zone is a smooth, strongly repeating daily wave whose level drifts with the season. The STL seasonal strength of 0.978 says almost everything: capture the daily cycle and the weekly calendar and most of the variance is accounted for. Every model that does so lands between MASE 0.368 and 0.421, a band containing a gradient booster, a foundation model that never saw this network, and an average of four numbers, while models that miss it, including a thirteen parameter SARIMA chosen by exhaustive search, are two to ten times worse.

Two results are worth carrying away. Weather covariates did not help and realised weather actively hurt, which for a network that might otherwise pay for a forecast feed is a useful negative finding. And the target's own recent history, not the calendar, carried the signal, because only it knows what this week's seasonal level is. The operational XGBoost model is the recommendation.

## 13. References

Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., Shen, H. et al. (2024) 'Chronos: learning the language of time series', *Transactions on Machine Learning Research*.

Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', *Proceedings of the 22nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, pp. 785 to 794.

Diebold, F. X. and Mariano, R. S. (1995) 'Comparing predictive accuracy', *Journal of Business and Economic Statistics*, 13(3), pp. 253 to 263.

Hong, T. and Fan, S. (2016) 'Probabilistic electric load forecasting: a tutorial review', *International Journal of Forecasting*, 32(3), pp. 914 to 938.

Hyndman, R. J. and Athanasopoulos, G. (2021) *Forecasting: principles and practice*. 3rd edn. Melbourne: OTexts.

Hyndman, R. J. and Koehler, A. B. (2006) 'Another look at measures of forecast accuracy', *International Journal of Forecasting*, 22(4), pp. 679 to 688.

Kwiatkowski, D., Phillips, P. C. B., Schmidt, P. and Shin, Y. (1992) 'Testing the null hypothesis of stationarity against the alternative of a unit root', *Journal of Econometrics*, 54(1), pp. 159 to 178.

Salam, A. and El Hibaoui, A. (2018) 'Comparison of machine learning algorithms for the power consumption prediction: a case study of Tetouan city', *6th International Renewable and Sustainable Energy Conference*, pp. 1 to 5.
