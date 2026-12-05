# Bakery AIAP Forecasting Pipeline

## Run

From the repository root, run:

```bash
uv sync
uv run bash run.sh
```

`run.sh` checks for `bakery.db` and runs `pipeline.py`. The pipeline writes
`submission.csv` in the repository root.

## Data audit

The SQLite source contains 436,800 sales rows (40 outlets, 30 items) and 33,600
holdout rows. The model uses the specified 12-unit tray capacity for all 30
items. It excludes 840 zero-tray non-delivery observations from training and
repairs 30 manual (`keyed_in == 1`) entries above physical capacity by
substituting the rounded, capacity-capped outlet-item median.

Under the pipeline's strict censoring condition
`units_sold >= 12 * trays_received`, 136,527 of 435,960 delivery observations
are censored (31.32%). A broader diagnostic counting observations within 2% of
capacity is 32.02%. These source-data counts differ slightly from the requested
31.96% estimate; the strict threshold used by the EM model is the one stated
above.

## Modeling and inventory decisions

The `HistGradientBoostingRegressor` uses Poisson loss. Two EM updates estimate
right-censored demand using the truncated-normal conditional expectation
`E[D | D >= capacity]`. Calendar features use pandas `dt.day_of_week`; the
features also include unit margin, promotion/holiday interactions, and a
historical outlet-item-weekday mean computed only from earlier observations.
This keeps target-derived features out of the same day's prediction.

Inventory uncertainty is estimated from out-of-sample residuals for each
`(outlet_id, item_id)` using an earlier 28-day calibration window. The
Newsvendor costs are `Cu = price - cost` and `Co = cost`; the optimizer
evaluates the discrete floor/ceiling tray counts around the normal critical
fractile and chooses the lower expected mismatch cost.

## Out-of-time validation

Validation covers 2026-08-03 through 2026-08-30 (28 days, 33,600
outlet-item-day rows). The model scores against observed sales when uncensored
and EM-conditional expected demand for stockout rows; costs and service level
use that same estimated demand.

| Metric | Result |
| --- | ---: |
| MAE | 6.779582 units |
| RMSE | 8.716024 units |
| R2 | 0.845532 |
| Weekday-baseline MAE | 7.138671 units |
| Realized mismatch cost | SGD 185,361.015674 |
| EM-demand perfect-foresight discrete floor | SGD 79,934.449766 |
| Mean recommended trays | 3.911458 |
| Achieved service level | 95.912436% |

The validation MAE is 0.359089 units lower than the weekday baseline. The
task's SGD 76,884 reference floor is also reproduced (SGD 76,883.530000 before
rounding) by the separate historical convention of treating sales within 2% of
capacity as stockouts and applying a 15% uplift. It is not the EM-demand floor
above: the two floors use different demand estimates. Because censored demand
is latent, both validation costs are estimates rather than observed hidden
demand costs.

## Submission checks

The generated CSV has exactly `date, outlet_id, item_id, predicted_demand,
trays`, 33,600 rows, no nulls, and `int64` tray values. `bakery.db`,
`submission.csv`, `.venv/`, and `__pycache__/` are ignored by Git.

## AI Tooling Disclosure

GitHub Copilot Agent assisted with pipeline implementation and documentation.
An LLM consistency audit compared the censoring and capacity rules, leakage
controls, Newsvendor formulas, and requested output schema against the
implemented code. Source counts were independently checked with SQLite; the
final pipeline was run with `uv run bash run.sh`, and its submission shape,
null count, and tray dtype were verified.
