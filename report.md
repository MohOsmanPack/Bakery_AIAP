# Report

## 1. Forecast metric

The forecast metric is mean absolute error (MAE):

\[
\operatorname{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

It measures forecast error directly in units, which helps Sinar Bakery's
central kitchen translate expected daily demand into ingredient quantities.
The same per-outlet and per-item demand signal supports night-shift staffing
decisions without letting a few unusually large errors dominate the score.
The measured 28-day out-of-time estimate is **6.779582 units per
outlet-item-day**.

## 2. Mismatch cost

The estimated realized mismatch cost of recommended trays over the 28-day
validation window across all outlets and items is **SGD 185,361.015674**.
The corresponding EM-demand perfect-foresight discrete tray floor is
**SGD 79,934.449766**. As an audit reference, the separate 98%-capacity plus
15%-uplift convention gives **SGD 76,883.530000** (approximately SGD 76,884);
it uses a different demand estimate from the EM model.

## 3. Data problems

- **Right-censored stockouts:** the verified strict condition
  `units_sold == 12 * trays_received` occurs in 136,514 of 435,960 delivery
  rows, or **31.31%**. The requested 31.96% is not the equality rate in the
  supplied database. The source has 136,544 rows at or above capacity
  (**31.32%**) and 139,626 rows within 2% of capacity (**32.03%**); neither
  broader measure is strict equality. The training EM step treats at/above
  capacity as censored after the specified manual-entry repairs. Sales at
  capacity hide demand beyond the recorded sales.
- **Manual-entry capacity violations:** **30** rows have
  `keyed_in == 1` and `units_sold > 12 * trays_received`. They are repaired
  using the rounded outlet-item median, capped at physical capacity, with an
  explicit `int64` cast for pandas 3.x lossless assignment.
- **Non-delivery closures:** **840** rows have `trays_received == 0`. These
  are closure/non-delivery observations, not zero-demand delivery days, and
  are excluded from model training.

## 4. How I got my estimates

Validation uses the final 28 days of labeled sales, 2026-08-03 through
2026-08-30, and trains only on earlier dates. The pipeline uses a
`HistGradientBoostingRegressor` with Poisson loss and performs two
EM updates: on each update, a truncated-normal conditional expectation
estimates demand for observations at the 12-units-per-tray censoring limit.
Calendar and price-margin features, operational interactions, and historical
outlet-item-weekday priors are calculated without using same-day or future
targets.

Residual dispersion for inventory decisions is calibrated from a separate
earlier out-of-sample window, by `(outlet_id, item_id)`. For each date/item/
outlet, the discrete Newsvendor decision compares the expected mismatch cost
at neighboring integer tray counts using
`Cu = price_sgd - unit_cost_sgd` and `Co = unit_cost_sgd`; it selects the
lower-cost count in multiples of 12 units. The backtest reports **weekday
baseline MAE 7.138671**, **RMSE 8.716024**, **R2 0.845532**, **realized
mismatch cost SGD 185,361.015674**, **perfect-foresight EM-demand floor
SGD 79,934.449766**, and **service level 95.912436%**. MAE beats the
leak-free weekday baseline by 0.359089 units. The labels for censored rows are
latent, so the associated error, cost, floor, and service figures are
model-based estimates, not direct observations of hidden demand.

## 5. How I used AI tools

GitHub Copilot Agent was used to develop and modularize the data loading,
capacity repair, feature building, EM fitting, backtest, and submission steps.
During EDA and schema auditing, the SQLite schema and source counts were
checked directly, including all 30 items, the 12-unit capacity rule, the
manual-entry violations, and the zero-tray closure rows. An LLM consistency
audit checked implementation details against the data and found two
important distinctions: pandas 3.x requires lossless integer assignment for
the repaired `units_sold` values, and zero-tray closure rows must not enter
training. It also checked the censored-demand definition and exposed that the
SGD 76,884 floor belongs to a 98%-capacity/15%-uplift convention, not the
strict-threshold EM demand estimate. After moving the pipeline into `src/`,
the complete runner was executed, the notebook cells were executed and saved,
and output row count, exact column order, null count, and integer tray dtype
were checked.
