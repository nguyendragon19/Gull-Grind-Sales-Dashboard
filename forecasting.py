"""Data cleaning and 2026 forecasting for the Gull & Grind dashboard.

Method in one paragraph
-----------------------
For each store we fit its own regression of log(daily sales at constant prices)
on day of week, month, holiday, festival, promotion, Brock session, temperature
and rain. Recent days count more (observation weights halve every 365 days) and
the forecast is shifted to the store's average level over the last 90 days. The
price increases are removed from history before fitting and added back after
forecasting, so a price rise is never counted twice.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA_DIR = Path(__file__).parent / "data"

WET_DAY_MM = 0.5            # a day with at least this much precipitation is "wet"
HALF_LIFE_DAYS = 365        # older days count half as much for every 365 days
LEVEL_WINDOW_DAYS = 90      # forecast is re-centred on the last 90 days of history
PRICE_RISE_2026 = 0.03      # +3% on 2026-04-01, announced by management
PRICE_RISE_2026_DATE = pd.Timestamp("2026-04-01")
SUMMER_MONTHS = (6, 7, 8)

FORMULA = ("log_real ~ C(dow) + C(month) + holiday_flag + C(festival) + promo"
           " + C(brock_session) + temp + wet")

STORE_SHORT = {"S01": "Downtown", "S02": "Port Dalhousie", "S03": "Niagara-on-the-Lake",
               "S04": "Brock Campus", "S05": "Niagara Falls"}


# ----------------------------------------------------------------------------
# Loading and cleaning
# ----------------------------------------------------------------------------
def load_raw():
    """Read the three CSV files (relative paths, so it works in any codespace)."""
    sales = pd.read_csv(DATA_DIR / "gull_grind_daily_sales.csv", parse_dates=["date"])
    stores = pd.read_csv(DATA_DIR / "gull_grind_stores.csv")
    calendar = pd.read_csv(DATA_DIR / "gull_grind_calendar_2026.csv", parse_dates=["date"])
    return sales, stores, calendar


def estimate_price_steps(sales):
    """Find the yearly menu price rises in the history.

    Coffee spend per customer jumps every 1 January. We measure each jump as the
    change in average (log) coffee spend per customer between the 5 months before
    and the 5 months after 1 January, after removing store-by-month seasonality,
    weekday and promotion effects.
    """
    open_days = sales[(sales["open"] == 1) & sales["total_sales"].notna()].copy()
    open_days["log_coffee_pc"] = np.log(open_days["coffee_sales"] / open_days["customers"])
    open_days["month"] = open_days["date"].dt.month
    open_days["dow"] = open_days["date"].dt.dayofweek
    fit = smf.ols("log_coffee_pc ~ C(store_id):C(month) + C(dow) + promo", data=open_days).fit()
    open_days["resid"] = fit.resid
    steps = {}
    for year in (2023, 2024, 2025):
        step_date = pd.Timestamp(f"{year}-01-01")
        before = open_days[(open_days["date"] >= step_date - pd.DateOffset(months=5))
                           & (open_days["date"] < step_date)]
        after = open_days[(open_days["date"] >= step_date)
                          & (open_days["date"] < step_date + pd.DateOffset(months=5))]
        steps[step_date] = float(np.exp(after["resid"].mean() - before["resid"].mean()) - 1)
    return steps


def add_price_index(frame, steps):
    """Add a price index (1.0 = prices at the start of 2022) for every date."""
    frame = frame.copy()
    index = pd.Series(1.0, index=frame["date"].unique())
    for step_date, rise in steps.items():
        index[index.index >= step_date] *= 1 + rise
    frame["price_index"] = frame["date"].map(index)
    return frame


def clean_sales(sales, steps=None):
    """Return the full daily table with helper columns (nothing is dropped)."""
    sales = sales.copy()
    # Weather is one regional series: fill the few missing temperatures by
    # interpolating between neighbouring days.
    temp_by_day = sales.groupby("date")["temp_high_c"].first().interpolate(method="time")
    sales["temp"] = sales["date"].map(temp_by_day)
    sales["wet"] = (sales["precip_mm"] >= WET_DAY_MM).astype(int)
    sales["holiday_name"] = sales["holiday"].fillna("No holiday")
    sales["festival"] = sales["event"].fillna("none")
    sales["holiday_flag"] = sales["holiday"].notna().astype(int)
    sales["dow"] = sales["date"].dt.dayofweek
    sales["month"] = sales["date"].dt.month
    # "has_sales" = open that day AND the sales figures are present.
    sales["has_sales"] = (sales["open"] == 1) & sales["total_sales"].notna()
    steps = steps if steps is not None else estimate_price_steps(sales)
    sales = add_price_index(sales, steps)
    sales["real_sales"] = sales["total_sales"] / sales["price_index"]
    sales["log_real"] = np.log(sales["real_sales"].where(sales["real_sales"] > 0))
    return sales


def prepare_calendar(calendar):
    """Add the same helper columns to the 2026 calendar."""
    calendar = calendar.copy()
    calendar["festival"] = calendar["event"].fillna("none")
    calendar["holiday_flag"] = calendar["holiday"].notna().astype(int)
    calendar["dow"] = calendar["date"].dt.dayofweek
    calendar["month"] = calendar["date"].dt.month
    return calendar


# ----------------------------------------------------------------------------
# Typical weather
# ----------------------------------------------------------------------------
def _smooth_day_of_year(series, window=21):
    """Average over +/- 10 days around each day of the year (wrapping the year)."""
    full = series.reindex(range(1, 367)).interpolate().bfill().ffill()
    padded = pd.concat([full.iloc[-window:], full, full.iloc[:window]])
    return padded.rolling(window, center=True, min_periods=1).mean().iloc[window:-window]


def typical_weather(sales):
    """Typical temperature and share of wet days for each day of the year (2022-2025)."""
    days = sales.drop_duplicates("date")
    by_day = days.groupby(days["date"].dt.dayofyear)
    return pd.DataFrame({"temp": _smooth_day_of_year(by_day["temp"].mean()),
                         "wet": _smooth_day_of_year(by_day["wet"].mean())})


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------
def fit_store(store_sales, as_of):
    """Fit one store's regression using days up to `as_of`."""
    train = store_sales[(store_sales["date"] <= as_of) & store_sales["has_sales"]]
    age_days = (as_of - train["date"]).dt.days
    weights = 0.5 ** (age_days / HALF_LIFE_DAYS)
    model = smf.wls(FORMULA, data=train, weights=weights).fit()
    recent = train[train["date"] > as_of - pd.Timedelta(days=LEVEL_WINDOW_DAYS)]
    level_shift = float((recent["log_real"] - model.predict(recent)).mean()) if len(recent) else 0.0
    levels = {col: set(train[col].unique()) for col in ("month", "dow", "festival", "brock_session")}
    modes = {col: train[col].mode().iloc[0] for col in levels}
    return {"model": model, "level_shift": level_shift, "levels": levels, "modes": modes,
            "n_days": len(train), "r2": float(model.rsquared)}


def fit_all(sales, as_of=None):
    """Fit every store. Returns {store_id: fitted-store dict}."""
    as_of = as_of or sales["date"].max()
    return {sid: fit_store(grp, as_of) for sid, grp in sales.groupby("store_id")}


def _predict_store(fit, rows):
    """Predict constant-price sales for open days, ignoring categories never seen in training."""
    rows = rows.copy()
    for col, seen in fit["levels"].items():
        rows.loc[~rows[col].isin(seen), col] = fit["modes"][col]
    log_pred = fit["model"].predict(rows) + fit["level_shift"]
    # exp(variance / 2) corrects the bias of turning a log forecast back into dollars
    return np.exp(log_pred + fit["model"].mse_resid / 2)


def price_index_2026(dates, last_price_index):
    """Prices stay at their end-2025 level until 2026-04-01, then rise 3%."""
    rise = np.where(pd.to_datetime(dates) >= PRICE_RISE_2026_DATE, 1 + PRICE_RISE_2026, 1.0)
    return last_price_index * rise


def forecast_2026(fits, calendar, typical, last_price_index,
                  temp_shift=0.0, shift_months=SUMMER_MONTHS, wet_shift=0.0):
    """Daily 2026 forecast for every row of the calendar.

    temp_shift  : degrees C added to the typical high in `shift_months`
    wet_shift   : change in the share of wet days (e.g. 0.10 = 10 points more)
    """
    cal = calendar.copy()
    doy = cal["date"].dt.dayofyear
    cal["temp"] = doy.map(typical["temp"]) + np.where(cal["month"].isin(shift_months), temp_shift, 0.0)
    cal["wet"] = (doy.map(typical["wet"]) + wet_shift).clip(0, 1)
    cal["brock_session"] = cal["brock_session"].astype(str)
    cal["price_index"] = price_index_2026(cal["date"], last_price_index)
    cal["forecast_total_sales"] = 0.0
    for sid, fit in fits.items():
        mask = (cal["store_id"] == sid) & (cal["open"] == 1)   # closed days stay at zero
        if mask.any():
            cal.loc[mask, "forecast_total_sales"] = (
                _predict_store(fit, cal.loc[mask]) * cal.loc[mask, "price_index"])
    cal["forecast_total_sales"] = cal["forecast_total_sales"].round(2)
    return cal


# ----------------------------------------------------------------------------
# Honest accuracy check
# ----------------------------------------------------------------------------
def weekly_error_table(frame, actual_col="total_sales", forecast_col="forecast"):
    """Average |actual - forecast| / actual in %, by store, over store-weeks with sales."""
    frame = frame.copy()
    frame["week"] = frame["date"].dt.to_period("W-SUN")
    weekly = frame.groupby(["store_id", "week"])[[actual_col, forecast_col]].sum()
    weekly = weekly[weekly[actual_col] > 0]
    weekly["pct_error"] = (weekly[actual_col] - weekly[forecast_col]).abs() / weekly[actual_col] * 100
    return weekly.groupby("store_id")["pct_error"].mean()


def backtest(sales, typical_source=None, tests=None):
    """Pretend it is the end of a past period, forecast the next one, compare.

    Uses typical weather (like the real forecast), so the errors include the
    effect of not knowing the actual weather.
    """
    tests = tests or {"2025, four older stores (trained on 2022-2024)": ("2024-12-31", "2025-01-01", "2025-12-31",
                                                         ["S01", "S02", "S03", "S04"]),
                      "Niagara Falls, Jul-Dec 2025 (trained to Jun 2025)": ("2025-06-30", "2025-07-01", "2025-12-31", ["S05"])}
    results = {}
    for label, (train_end, start, end, only) in tests.items():
        train_end = pd.Timestamp(train_end)
        history = sales[sales["date"] <= train_end]
        typical = typical_weather(history)
        fits = {sid: fit_store(g, train_end) for sid, g in history.groupby("store_id")
                if only is None or sid in only}
        test = sales[(sales["date"] >= start) & (sales["date"] <= end)
                     & sales["store_id"].isin(fits)].copy()
        test["temp"] = test["date"].dt.dayofyear.map(typical["temp"])
        test["wet"] = test["date"].dt.dayofyear.map(typical["wet"])
        test["forecast"] = 0.0
        for sid, fit in fits.items():
            mask = (test["store_id"] == sid) & (test["open"] == 1)
            test.loc[mask, "forecast"] = _predict_store(fit, test.loc[mask]) * test.loc[mask, "price_index"]
        results[label] = weekly_error_table(test)
    return results


def naive_error_2025(sales):
    """Benchmark: copy each store's sales from the same weekday a year earlier."""
    lookup = sales.set_index(["store_id", "date"])["total_sales"]
    test = sales[(sales["date"].dt.year == 2025) & (sales["store_id"] != "S05")].copy()
    keys = list(zip(test["store_id"], test["date"] - pd.Timedelta(days=364)))
    test["forecast"] = lookup.reindex(keys).to_numpy()
    return weekly_error_table(test.dropna(subset=["forecast"]))
