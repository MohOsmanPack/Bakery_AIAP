from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "data" / "bakery.db"
SUBMISSION = ROOT / "submission.csv"
UNITS_PER_TRAY = 12
BACKTEST_START = pd.Timestamp("2026-08-03")
SIGMA_START = BACKTEST_START - pd.Timedelta(days=28)
EM_ROUNDS = 2
FEATURE_COLUMNS = [
    "outlet_id",
    "item_id",
    "location_type",
    "price_sgd",
    "unit_cost_sgd",
    "unit_margin",
    "public_holiday",
    "school_holiday",
    "promo",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "weekday_prior",
    "weekday_x_promo",
    "weekday_x_holiday",
    "weekend_x_school_holiday",
    "margin_x_promo",
    "prior_x_promo",
]
GROUP_COLUMNS = ["outlet_id", "item_id"]
PRIOR_COLUMNS = ["outlet_id", "item_id", "day_of_week"]
CATEGORICAL_COLUMNS = ["outlet_id", "item_id", "location_type"]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not DATABASE.is_file():
        raise FileNotFoundError(f"Database not found: {DATABASE}")
    with sqlite3.connect(DATABASE) as connection:
        sales = pd.read_sql_query("SELECT * FROM sales", connection)
        holdout = pd.read_sql_query("SELECT * FROM holdout", connection)
    if len(sales) != 436_800 or len(holdout) != 33_600:
        raise ValueError(
            f"Unexpected source dimensions: sales={len(sales):,}, "
            f"holdout={len(holdout):,}"
        )
    for frame in (sales, holdout):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    return sales, holdout


def repair_capacity_violations(
    observations: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    repaired = observations.copy().reset_index(drop=True)
    max_capacity = repaired["trays_received"].mul(UNITS_PER_TRAY)
    violation = (
        repaired["keyed_in"].eq(1)
        & repaired["units_sold"].gt(max_capacity)
    )
    if not violation.any():
        return repaired

    medians = reference.groupby(GROUP_COLUMNS, observed=True)["units_sold"].median()
    keys = pd.MultiIndex.from_frame(repaired.loc[violation, GROUP_COLUMNS])
    grp_median = pd.Series(keys.map(medians.to_dict()), index=repaired.index[violation])
    repaired.loc[violation, "units_sold"] = np.round(
        np.minimum(grp_median, max_capacity.loc[violation])
    ).astype("int64")
    return repaired


def make_category_levels(
    sales: pd.DataFrame, holdout: pd.DataFrame
) -> dict[str, list[str]]:
    levels: dict[str, list[str]] = {}
    for column in CATEGORICAL_COLUMNS:
        values = pd.concat([sales[column], holdout[column]], ignore_index=True)
        levels[column] = sorted(values.dropna().astype(str).unique().tolist())
    return levels


def add_calendar_features(
    frame: pd.DataFrame,
    category_levels: dict[str, list[str]],
    weekday_prior: np.ndarray,
) -> pd.DataFrame:
    features = frame.reset_index(drop=True).copy()
    dates = pd.to_datetime(features["date"], errors="raise")
    features["day_of_week"] = dates.dt.day_of_week.astype("int64")
    features["is_weekend"] = features["day_of_week"].ge(5).astype("int64")
    features["day_of_month"] = dates.dt.day.astype("int64")
    features["month"] = dates.dt.month.astype("int64")
    features["unit_margin"] = features["price_sgd"] - features["unit_cost_sgd"]
    features["weekday_prior"] = np.asarray(weekday_prior, dtype="float64")
    features["weekday_x_promo"] = features["day_of_week"] * features["promo"]
    features["weekday_x_holiday"] = (
        features["day_of_week"] * features["public_holiday"]
    )
    features["weekend_x_school_holiday"] = (
        features["is_weekend"] * features["school_holiday"]
    )
    features["margin_x_promo"] = features["unit_margin"] * features["promo"]
    features["prior_x_promo"] = features["weekday_prior"] * features["promo"]
    for column, categories in category_levels.items():
        features[column] = pd.Categorical(
            features[column].astype(str), categories=categories
        )
    return features[FEATURE_COLUMNS]


def make_training_features(
    history: pd.DataFrame,
    targets: np.ndarray,
    category_levels: dict[str, list[str]],
) -> pd.DataFrame:
    work = history.reset_index(drop=True).copy()
    work["_row"] = np.arange(len(work))
    work["_target"] = targets
    work["day_of_week"] = work["date"].dt.day_of_week
    work = work.sort_values(["date", "_row"], kind="stable")
    work["weekday_prior"] = work.groupby(
        PRIOR_COLUMNS, observed=True, sort=False
    )["_target"].transform(
        lambda values: values.shift().expanding(min_periods=1).mean()
    )

    daily_mean = work.groupby("date", sort=True)["_target"].mean()
    global_prior = daily_mean.shift().expanding(min_periods=1).mean()
    work["weekday_prior"] = work["weekday_prior"].fillna(
        work["date"].map(global_prior)
    )
    features_in_order = work.sort_values("_row", kind="stable")
    priors = features_in_order["weekday_prior"].fillna(0.0).to_numpy()
    return add_calendar_features(history, category_levels, priors)


def make_future_features(
    history: pd.DataFrame,
    targets: np.ndarray,
    future: pd.DataFrame,
    category_levels: dict[str, list[str]],
) -> pd.DataFrame:
    prior_history = history[PRIOR_COLUMNS[:2]].copy()
    prior_history["day_of_week"] = history["date"].dt.day_of_week
    prior_history["_target"] = targets
    prior_means = prior_history.groupby(
        PRIOR_COLUMNS, observed=True, sort=False
    )["_target"].mean()
    future_keys = pd.MultiIndex.from_arrays(
        [
            future["outlet_id"].to_numpy(),
            future["item_id"].to_numpy(),
            pd.to_datetime(future["date"]).dt.day_of_week.to_numpy(),
        ],
        names=PRIOR_COLUMNS,
    )
    global_mean = float(np.mean(targets))
    priors = pd.Series(future_keys.map(prior_means.to_dict())).fillna(global_mean)
    return add_calendar_features(future, category_levels, priors.to_numpy())


def _conditional_mean(
    mean: np.ndarray, sigma: np.ndarray, lower_bound: np.ndarray
) -> np.ndarray:
    safe_sigma = np.maximum(np.asarray(sigma, dtype="float64"), 1e-3)
    z = (np.asarray(lower_bound, dtype="float64") - mean) / safe_sigma
    log_mills_ratio = norm.logpdf(z) - log_ndtr(-z)
    mills_ratio = np.exp(np.minimum(log_mills_ratio, 50.0))
    return np.maximum(lower_bound, mean + safe_sigma * mills_ratio)


def _residual_sigma_map(
    frame: pd.DataFrame, residuals: np.ndarray, mask: np.ndarray
) -> tuple[dict[tuple[str, str], float], float]:
    residual_frame = frame.loc[mask, GROUP_COLUMNS].copy()
    residual_frame["_residual"] = residuals[mask]
    global_sigma = float(residual_frame["_residual"].std(ddof=1))
    if not np.isfinite(global_sigma) or global_sigma < 1e-3:
        global_sigma = 1.0
    group_sigma = residual_frame.groupby(
        GROUP_COLUMNS, observed=True
    )["_residual"].std(ddof=1)
    group_sigma = group_sigma.where(group_sigma.ge(1e-3), global_sigma).fillna(
        global_sigma
    )
    return {
        (str(outlet), str(item)): float(sigma)
        for (outlet, item), sigma in group_sigma.items()
    }, global_sigma


def _sigmas_for_rows(
    frame: pd.DataFrame,
    sigma_map: dict[tuple[str, str], float],
    fallback: float,
) -> np.ndarray:
    return np.fromiter(
        (
            sigma_map.get((str(outlet), str(item)), fallback)
            for outlet, item in zip(
                frame["outlet_id"], frame["item_id"], strict=True
            )
        ),
        dtype="float64",
        count=len(frame),
    )


def fit_em_model(
    history: pd.DataFrame, category_levels: dict[str, list[str]]
) -> tuple[HistGradientBoostingRegressor, np.ndarray]:
    targets = history["units_sold"].to_numpy(dtype="float64")
    capacity = history["trays_received"].to_numpy(dtype="float64") * UNITS_PER_TRAY
    censored = targets >= capacity
    uncensored = ~censored
    model: HistGradientBoostingRegressor

    for round_number in range(EM_ROUNDS + 1):
        features = make_training_features(history, targets, category_levels)
        model = HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=120,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            categorical_features="from_dtype",
            early_stopping=False,
            random_state=42,
        )
        model.fit(features, targets)
        if round_number == EM_ROUNDS:
            break

        fitted = model.predict(features)
        sigma_map, global_sigma = _residual_sigma_map(
            history, targets - fitted, uncensored
        )
        censored_sigma = _sigmas_for_rows(
            history.loc[censored], sigma_map, global_sigma
        )
        targets[censored] = _conditional_mean(
            fitted[censored], censored_sigma, capacity[censored]
        )
        print(
            f"  EM update {round_number + 1}/{EM_ROUNDS}: "
            f"mean censored demand={targets[censored].mean():.3f}"
        )
    return model, targets


def _out_of_sample_sigmas(
    training: pd.DataFrame,
    calibration: pd.DataFrame,
    category_levels: dict[str, list[str]],
) -> tuple[dict[tuple[str, str], float], float]:
    model, training_targets = fit_em_model(training, category_levels)
    features = make_future_features(
        training, training_targets, calibration, category_levels
    )
    predictions = model.predict(features)
    observed = calibration["units_sold"].to_numpy(dtype="float64")
    capacity = (
        calibration["trays_received"].to_numpy(dtype="float64") * UNITS_PER_TRAY
    )
    uncensored = observed < capacity
    return _residual_sigma_map(calibration, observed - predictions, uncensored)


def _expected_mismatch_cost(
    mean: np.ndarray,
    sigma: np.ndarray,
    trays: np.ndarray,
    underage_cost: np.ndarray,
    overage_cost: np.ndarray,
) -> np.ndarray:
    supply = trays * UNITS_PER_TRAY
    safe_sigma = np.maximum(sigma, 1e-3)
    z = (supply - mean) / safe_sigma
    density = norm.pdf(z)
    expected_underage = safe_sigma * (density - z * norm.sf(z))
    expected_overage = safe_sigma * (density + z * norm.cdf(z))
    return underage_cost * np.maximum(expected_underage, 0.0) + (
        overage_cost * np.maximum(expected_overage, 0.0)
    )


def optimize_trays(
    mean: np.ndarray,
    sigma: np.ndarray,
    price: np.ndarray,
    cost: np.ndarray,
) -> np.ndarray:
    underage_cost = np.maximum(price - cost, 0.0)
    overage_cost = np.maximum(cost, 1e-6)
    fractile = underage_cost / (underage_cost + overage_cost)
    units_quantile = mean + sigma * norm.ppf(
        np.clip(fractile, 1e-8, 1.0 - 1e-8)
    )
    floor_trays = np.maximum(0, np.floor(units_quantile / UNITS_PER_TRAY)).astype(
        "int64"
    )
    ceil_trays = np.maximum(0, np.ceil(units_quantile / UNITS_PER_TRAY)).astype(
        "int64"
    )
    floor_cost = _expected_mismatch_cost(
        mean, sigma, floor_trays, underage_cost, overage_cost
    )
    ceil_cost = _expected_mismatch_cost(
        mean, sigma, ceil_trays, underage_cost, overage_cost
    )
    trays = np.where(ceil_cost < floor_cost, ceil_trays, floor_trays)
    trays[underage_cost <= 0.0] = 0
    return trays.astype("int64")


def _realized_mismatch_cost(
    demand: np.ndarray,
    trays: np.ndarray,
    price: np.ndarray,
    cost: np.ndarray,
) -> np.ndarray:
    supply = trays * UNITS_PER_TRAY
    return np.maximum(demand - supply, 0.0) * (price - cost) + np.maximum(
        supply - demand, 0.0
    ) * cost


def run_backtest(
    sales: pd.DataFrame, category_levels: dict[str, list[str]]
) -> tuple[dict[str, float], dict[tuple[str, str], float], float]:
    raw_training = sales.loc[sales["date"] < BACKTEST_START].copy()
    raw_validation = sales.loc[sales["date"] >= BACKTEST_START].copy()
    if raw_validation["date"].nunique() != 28:
        raise ValueError(
            f"Expected a 28-day backtest; got {raw_validation['date'].nunique()} days"
        )
    training = repair_capacity_violations(raw_training, raw_training)
    validation = repair_capacity_violations(raw_validation, raw_training)
    training = training.loc[training["trays_received"] > 0].reset_index(drop=True)
    validation = validation.loc[validation["trays_received"] > 0].reset_index(
        drop=True
    )

    raw_calibration_training = training.loc[
        training["date"] < SIGMA_START
    ].copy()
    raw_calibration = training.loc[
        training["date"] >= SIGMA_START
    ].copy()
    sigma_map, global_sigma = _out_of_sample_sigmas(
        raw_calibration_training, raw_calibration, category_levels
    )
    model, training_targets = fit_em_model(training, category_levels)
    validation_features = make_future_features(
        training, training_targets, validation, category_levels
    )
    predictions = model.predict(validation_features)
    sigmas = _sigmas_for_rows(validation, sigma_map, global_sigma)

    observed = validation["units_sold"].to_numpy(dtype="float64")
    capacity = (
        validation["trays_received"].to_numpy(dtype="float64") * UNITS_PER_TRAY
    )
    censored = observed >= capacity
    actual = observed.copy()
    actual[censored] = _conditional_mean(
        predictions[censored], sigmas[censored], capacity[censored]
    )
    baseline = validation_features["weekday_prior"].to_numpy(dtype="float64")
    recommended = optimize_trays(
        predictions,
        sigmas,
        validation["price_sgd"].to_numpy(dtype="float64"),
        validation["unit_cost_sgd"].to_numpy(dtype="float64"),
    )
    prices = validation["price_sgd"].to_numpy(dtype="float64")
    costs = validation["unit_cost_sgd"].to_numpy(dtype="float64")

    best_known_floor = np.maximum(
        0.0,
        np.floor(actual / UNITS_PER_TRAY),
    ).astype("int64")
    best_known_ceil = np.maximum(
        0.0,
        np.ceil(actual / UNITS_PER_TRAY),
    ).astype("int64")
    floor_realized = _realized_mismatch_cost(
        actual, best_known_floor, prices, costs
    )
    ceil_realized = _realized_mismatch_cost(
        actual, best_known_ceil, prices, costs
    )
    benchmark_rows = raw_validation.loc[raw_validation["trays_received"] > 0]
    reference_demand = benchmark_rows["units_sold"].to_numpy(dtype="float64")
    reference_capacity = (
        benchmark_rows["trays_received"].to_numpy(dtype="float64") * UNITS_PER_TRAY
    )
    near_stockout = reference_demand >= 0.98 * reference_capacity
    reference_demand[near_stockout] *= 1.15
    reference_prices = benchmark_rows["price_sgd"].to_numpy(dtype="float64")
    reference_costs = benchmark_rows["unit_cost_sgd"].to_numpy(dtype="float64")
    reference_floor_trays = np.maximum(
        0.0, np.floor(reference_demand / UNITS_PER_TRAY)
    ).astype("int64")
    reference_ceil_trays = np.maximum(
        0.0, np.ceil(reference_demand / UNITS_PER_TRAY)
    ).astype("int64")
    reference_floor_cost = _realized_mismatch_cost(
        reference_demand, reference_floor_trays, reference_prices, reference_costs
    )
    reference_ceil_cost = _realized_mismatch_cost(
        reference_demand, reference_ceil_trays, reference_prices, reference_costs
    )
    service_level = np.minimum(recommended * UNITS_PER_TRAY, actual).sum() / max(
        actual.sum(), 1e-12
    )
    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": float(r2_score(actual, predictions)),
        "weekday_baseline_mae": float(mean_absolute_error(actual, baseline)),
        "realized_mismatch_cost": float(
            _realized_mismatch_cost(actual, recommended, prices, costs).sum()
        ),
        "perfect_foresight_cost_floor": float(
            np.minimum(floor_realized, ceil_realized).sum()
        ),
        "reference_98pct_cost_floor": float(
            np.minimum(reference_floor_cost, reference_ceil_cost).sum()
        ),
        "mean_recommended_trays": float(recommended.mean()),
        "service_level": float(service_level),
        "validation_rows": float(len(validation)),
        "validation_censored_pct": float(100.0 * censored.mean()),
        "oos_residual_sigma": global_sigma,
    }

    print("\nOut-of-time validation (2026-08-03 through 2026-08-30):")
    print(f"  Daily MAE: {metrics['mae']:.6f} units")
    print(f"  Daily RMSE: {metrics['rmse']:.6f} units")
    print(f"  Daily R2: {metrics['r2']:.6f}")
    print(f"  Weekday-baseline MAE: {metrics['weekday_baseline_mae']:.6f} units")
    print(f"  Realized mismatch cost: SGD {metrics['realized_mismatch_cost']:.6f}")
    print(
        "  Perfect-foresight cost floor: "
        f"SGD {metrics['perfect_foresight_cost_floor']:.6f}"
    )
    print(
        "  Reference floor (98%-capacity, 15% uplift): "
        f"SGD {metrics['reference_98pct_cost_floor']:.6f}"
    )
    print(f"  Mean recommended trays: {metrics['mean_recommended_trays']:.6f}")
    print(f"  Achieved service level: {metrics['service_level']:.6%}")
    print(
        f"  Evaluated rows: {len(validation):,}; "
        f"EM-estimated stockouts: {metrics['validation_censored_pct']:.2f}%"
    )
    validation_residual_mask = ~censored
    validation_sigma_map, validation_global_sigma = _residual_sigma_map(
        validation, actual - predictions, validation_residual_mask
    )
    return metrics, validation_sigma_map, validation_global_sigma


def build_submission(
    sales: pd.DataFrame,
    holdout: pd.DataFrame,
    category_levels: dict[str, list[str]],
    sigma_map: dict[tuple[str, str], float],
    global_sigma: float,
) -> pd.DataFrame:
    training = repair_capacity_violations(sales, sales)
    training = training.loc[training["trays_received"] > 0].reset_index(drop=True)
    model, targets = fit_em_model(training, category_levels)
    features = make_future_features(training, targets, holdout, category_levels)
    predictions = model.predict(features)
    sigmas = _sigmas_for_rows(holdout, sigma_map, global_sigma)
    trays = optimize_trays(
        predictions,
        sigmas,
        holdout["price_sgd"].to_numpy(dtype="float64"),
        holdout["unit_cost_sgd"].to_numpy(dtype="float64"),
    )
    submission = pd.DataFrame(
        {
            "date": holdout["date"].dt.strftime("%Y-%m-%d"),
            "outlet_id": holdout["outlet_id"],
            "item_id": holdout["item_id"],
            "predicted_demand": predictions,
            "trays": trays,
        }
    )
    if len(submission) != 33_600:
        raise AssertionError(f"Expected 33,600 submission rows, got {len(submission)}")
    if submission.isna().any().any():
        raise AssertionError("Submission contains null values")
    if submission["trays"].dtype != np.dtype("int64"):
        raise AssertionError(
            f"Expected int64 tray predictions, got {submission['trays'].dtype}"
        )
    submission.to_csv(SUBMISSION, index=False)
    print(
        f"\nSaved {SUBMISSION.name}: {len(submission):,} rows, "
        f"{submission.isna().sum().sum()} nulls, "
        f"trays dtype={submission['trays'].dtype}"
    )
    return submission


def main() -> None:
    sales_raw, holdout = load_data()
    category_levels = make_category_levels(sales_raw, holdout)
    violation_count = int(
        (
            sales_raw["keyed_in"].eq(1)
            & sales_raw["units_sold"].gt(
                sales_raw["trays_received"] * UNITS_PER_TRAY
            )
        ).sum()
    )
    clean_sales = repair_capacity_violations(sales_raw, sales_raw)
    non_delivery_count = int(clean_sales["trays_received"].eq(0).sum())
    delivery_sales = clean_sales.loc[clean_sales["trays_received"] > 0]
    stockout_count = int(
        (
            delivery_sales["units_sold"]
            >= delivery_sales["trays_received"] * UNITS_PER_TRAY
        ).sum()
    )
    near_stockout_count = int(
        (
            delivery_sales["units_sold"]
            >= 0.98 * delivery_sales["trays_received"] * UNITS_PER_TRAY
        ).sum()
    )
    print(
        f"Data audit: {len(sales_raw):,} sales rows, {len(holdout):,} holdout rows; "
        f"{non_delivery_count:,} zero-tray rows excluded; "
        f"{violation_count} manual capacity violations repaired; "
        f"{stockout_count:,}/{len(delivery_sales):,} delivery rows censored "
        f"({100.0 * stockout_count / len(delivery_sales):.2f}%); "
        f"{near_stockout_count:,} rows within 2% of capacity "
        f"({100.0 * near_stockout_count / len(delivery_sales):.2f}%)."
    )

    _, sigma_map, global_sigma = run_backtest(sales_raw, category_levels)
    submission = build_submission(
        sales_raw, holdout, category_levels, sigma_map, global_sigma
    )
    submission.to_csv(SUBMISSION, index=False)


if __name__ == "__main__":
    main()
