"""Gull & Grind Sales Dashboard: explore four years of sales and see the 2026 forecast.

Run with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import forecasting as fc

st.set_page_config(page_title="Gull & Grind Sales Dashboard", page_icon="☕", layout="wide")

# Measures the user can choose: label -> (column, unit used on chart axes)
MEASURES = {
    "Customers": ("customers", "customers"),
    "Total sales": ("total_sales", "$ (CAD)"),
    "Coffee sales": ("coffee_sales", "$ (CAD)"),
    "Ice-cream sales": ("ice_cream_sales", "$ (CAD)"),
    "Food sales": ("food_sales", "$ (CAD)"),
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SESSIONS = {"classes": "Classes", "exams": "Exams", "reading_week": "Reading week",
            "summer_session": "Summer session", "break": "Break"}


# ----------------------------------------------------------------------------
# Loading data (cached so the app stays fast)
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load and clean all data; also collect facts for the 'About the data' page."""
    raw_sales, stores, calendar = fc.load_raw()
    steps = fc.estimate_price_steps(raw_sales)
    history = fc.clean_sales(raw_sales, steps)
    history["Store"] = history["store_id"].map(fc.STORE_SHORT)
    stores["Store"] = stores["store_id"].map(fc.STORE_SHORT)
    facts = {
        "rows": len(raw_sales),
        "closed": raw_sales[raw_sales["open"] == 0].groupby("store_id").size(),
        "missing_sales": raw_sales[(raw_sales["open"] == 1) & raw_sales["total_sales"].isna()]
        [["date", "store_id"]],
        "missing_temp_days": sorted(raw_sales.loc[raw_sales["temp_high_c"].isna(), "date"].unique()),
        "steps": steps,
    }
    return history, stores, fc.prepare_calendar(calendar), facts


@st.cache_resource
def get_models(_history):
    """Fit one regression per store, plus typical weather and the end-2025 price level."""
    fits = fc.fit_all(_history)
    typical = fc.typical_weather(_history)
    last_price = _history.loc[_history["date"] == _history["date"].max(), "price_index"].iloc[0]
    return fits, typical, last_price


@st.cache_data
def run_accuracy_check(_history):
    """Past-year test of the method, plus the 'same weekday last year' benchmark."""
    return fc.backtest(_history), fc.naive_error_2025(_history)


@st.cache_data
def run_scenario(temp_shift, shift_months, wet_shift):
    """2026 daily forecast for a weather scenario (0, (), 0 = typical weather)."""
    fits, typical, last_price = get_models(history)
    return fc.forecast_2026(fits, calendar, typical, last_price,
                            temp_shift=temp_shift, shift_months=shift_months, wet_shift=wet_shift)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def axis_label(measure, per_day=False):
    """Axis text with units, e.g. 'Total sales per open day ($ CAD)'."""
    unit = MEASURES[measure][1]
    return f"{measure}{' per open day' if per_day else ''} ({unit})"


def money(value):
    return f"${value:,.0f}"


def pct_change(new, old):
    """Percent change, or None when there is nothing to compare with."""
    if old is None or pd.isna(old) or old == 0 or pd.isna(new):
        return None
    return (new / old - 1) * 100


def totals_by_period(df, column, frequency):
    """Add up a column by store and by day, week (Mon-Sun) or month. Open days only."""
    freq = {"Daily": "D", "Weekly": "W-MON", "Monthly": "MS"}[frequency]
    options = {"closed": "left", "label": "left"} if freq == "W-MON" else {}
    grouped = df.groupby(["Store", pd.Grouper(key="date", freq=freq, **options)])
    return grouped[column].sum(min_count=1).reset_index().dropna(subset=[column])


def ratio_by_period(df, top, bottom, frequency):
    """Ratio of two columns (e.g. sales / customers) by store and period."""
    a = totals_by_period(df, top, frequency)
    b = totals_by_period(df, bottom, frequency)
    merged = a.merge(b, on=["Store", "date"])
    merged["value"] = merged[top] / merged[bottom]
    return merged[["Store", "date", "value"]]


def kpis(df):
    """The four headline numbers for a table of open days."""
    sales, customers, hours = df["total_sales"].sum(), df["customers"].sum(), df["staff_hours"].sum()
    return {
        "Total sales": sales,
        "Customers": customers,
        "Sales per customer": sales / customers if customers else np.nan,
        "Customers per staff hour": customers / hours if hours else np.nan,
    }


def show_chart(fig, caption):
    """Draw a chart and the one-sentence 'how to read it' caption below."""
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    st.plotly_chart(fig, width="stretch")
    st.caption(caption)


# ----------------------------------------------------------------------------
# Load everything and build the sidebar controls
# ----------------------------------------------------------------------------
history, stores_table, calendar, facts = load_data()
open_days = history[history["has_sales"]]          # averages and charts use open days only

st.sidebar.title("☕ Gull & Grind")
st.sidebar.caption("Choose what to look at. Every page responds to these choices.")
store_names = st.sidebar.multiselect("Stores", list(fc.STORE_SHORT.values()),
                                     default=list(fc.STORE_SHORT.values()))
first_day, last_day = history["date"].min().date(), history["date"].max().date()
date_choice = st.sidebar.date_input("Date range", value=(last_day.replace(month=1, day=1), last_day),
                                    min_value=first_day, max_value=last_day)
measure = st.sidebar.selectbox("Measure", list(MEASURES), index=1)
measure_col = MEASURES[measure][0]

st.title("Gull & Grind Sales Dashboard")
if not store_names:
    st.info("Pick at least one store in the sidebar to see the charts.")
    st.stop()
if len(date_choice) != 2:
    st.info("Pick both a start date and an end date in the sidebar.")
    st.stop()

start, end = pd.Timestamp(date_choice[0]), pd.Timestamp(date_choice[1])
chosen = open_days[open_days["Store"].isin(store_names) & open_days["date"].between(start, end)]
if chosen.empty:
    st.warning("No open days for these stores in this date range. Try a wider range.")
    st.stop()

tabs = st.tabs(["Overview", "Trends", "Patterns", "Weather", "Efficiency", "2026 forecast", "About the data"])

# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
with tabs[0]:
    st.header("How is each store doing?")
    # Like-for-like comparison: only store-days that were open both this year and a year earlier.
    last_year = open_days[open_days["Store"].isin(store_names)].copy()
    last_year["date"] = last_year["date"] + pd.DateOffset(years=1)
    last_year = last_year.drop_duplicates(["Store", "date"])
    compare_cols = list(dict.fromkeys(["total_sales", "customers", "staff_hours", measure_col]))
    matched = chosen.merge(last_year[["Store", "date"] + compare_cols], on=["Store", "date"],
                           suffixes=("", "_before"))
    before_frame = matched[["Store", "date"] + [c + "_before" for c in compare_cols]]
    before_frame.columns = ["Store", "date"] + compare_cols

    now_all = kpis(chosen)
    now_like = kpis(matched) if len(matched) else {}
    before = kpis(before_frame) if len(matched) else {}

    columns = st.columns(4)
    formats = {"Total sales": money, "Customers": lambda v: f"{v:,.0f}",
               "Sales per customer": lambda v: f"${v:,.2f}",
               "Customers per staff hour": lambda v: f"{v:,.2f}"}
    for column, (label, value) in zip(columns, now_all.items()):
        change = pct_change(now_like.get(label), before.get(label)) if len(matched) else None
        column.metric(label, formats[label](value),
                      delta=None if change is None else f"{change:+.1f}% vs a year earlier")
    if len(matched):
        st.caption(f"Each number covers open days in your date range. The change compares the {len(matched):,} "
                   "store-days that were also open on the same date a year earlier.")
    else:
        st.caption("There is no data a year earlier for this choice, so no comparison is shown. "
                   "Try a date range that starts at least a year after the first sales day (1 Jan 2023 or later).")

    per_store = chosen.groupby("Store").agg(sales=("total_sales", "sum"), customers=("customers", "sum"),
                                            hours=("staff_hours", "sum"), shown=(measure_col, "sum"),
                                            days=("date", "count")).reset_index()
    if len(matched):
        now_by_store = matched.groupby("Store")[measure_col].sum()
        before_by_store = before_frame.groupby("Store")[measure_col].sum()
        per_store["Change vs a year earlier (%)"] = per_store["Store"].map(
            lambda s: pct_change(now_by_store.get(s), before_by_store.get(s)))
    else:
        per_store["Change vs a year earlier (%)"] = None
    left, right = st.columns([3, 2])
    with left:
        fig = px.bar(per_store, x="Store", y="shown", color="Store",
                     labels={"shown": axis_label(measure)}, title=f"{measure} by store")
        fig.update_layout(showlegend=False)
        show_chart(fig, "Each bar adds up the chosen measure over the open days in your date range.")
    with right:
        locations = per_store.merge(stores_table[["Store", "latitude", "longitude"]], on="Store")
        locations["size"] = 400 + 4000 * locations["shown"] / locations["shown"].max()
        st.subheader("Where the stores are")
        st.map(locations, latitude="latitude", longitude="longitude", size="size")
        st.caption("Bigger circles mean a larger value of the chosen measure.")
    table = per_store[["Store", "days", "sales", "customers", "Change vs a year earlier (%)"]].rename(
        columns={"days": "Open days", "sales": "Total sales ($)", "customers": "Customers"})
    st.dataframe(table.round(1), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------
# Trends
# ----------------------------------------------------------------------------
with tabs[1]:
    st.header("When did sales go up or down?")
    frequency = st.radio("Show totals by", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True)
    series = totals_by_period(chosen, measure_col, frequency)
    fig = px.line(series, x="date", y=measure_col, color="Store",
                  labels={"date": "Date", measure_col: axis_label(measure)},
                  title=f"{measure}: {frequency.lower()} totals by store")
    show_chart(fig, "Each line is one store; a gap means the store was closed for the whole period. "
                    "The first and last periods can be partial.")

# ----------------------------------------------------------------------------
# Patterns
# ----------------------------------------------------------------------------
with tabs[2]:
    st.header("Which days are busy and which are quiet?")
    grouping = st.radio("Compare the average open day by", ["Day of week", "Month", "Holiday", "Festival",
                                                            "Brock session"], horizontal=True)
    pattern_df = chosen.copy()
    if grouping == "Day of week":
        pattern_df["group"] = pattern_df["dow"].map(dict(enumerate(WEEKDAYS)))
        order = WEEKDAYS
    elif grouping == "Month":
        pattern_df["group"] = pattern_df["month"].map(dict(enumerate(MONTHS, start=1)))
        order = MONTHS
    elif grouping == "Holiday":
        pattern_df["group"] = pattern_df["holiday"].fillna("Ordinary day")
        order = ["Ordinary day"] + sorted(pattern_df["holiday"].dropna().unique())
    elif grouping == "Festival":
        pattern_df["group"] = pattern_df["event"].fillna("No festival")
        order = ["No festival"] + sorted(pattern_df["event"].dropna().unique())
    else:
        pattern_df["group"] = pattern_df["brock_session"].map(SESSIONS)
        order = list(SESSIONS.values())
    summary = pattern_df.groupby(["group", "Store"]).agg(average=(measure_col, "mean"),
                                                        days=("date", "count")).reset_index()
    fig = px.bar(summary, x="group", y="average", color="Store", barmode="group",
                 category_orders={"group": order}, hover_data={"days": True},
                 labels={"group": grouping, "average": axis_label(measure, per_day=True),
                         "days": "Open days counted"},
                 title=f"Average {measure.lower()} per open day, by {grouping.lower()}")
    caption = "Each bar is the average over open days only; hover to see how many days it is based on."
    if grouping == "Brock session":
        caption += " The session matters most for the Brock Campus store, which follows the academic calendar."
    show_chart(fig, caption)

# ----------------------------------------------------------------------------
# Weather
# ----------------------------------------------------------------------------
with tabs[3]:
    st.header("How much does the weather matter?")
    low, high = float(np.floor(history["temp"].min())), float(np.ceil(history["temp"].max()))
    temp_range = st.slider("Only show days with a high between (°C)", low, high, (low, high), step=1.0)
    weather_df = chosen[chosen["temp"].between(*temp_range)]
    if len(weather_df) < 2:
        st.warning("Too few days in this temperature range. Widen the slider.")
    else:
        fig = px.scatter(weather_df, x="temp", y=measure_col, facet_col="Store", facet_col_wrap=3,
                         color="Store", opacity=0.45, trendline="ols",
                         labels={"temp": "Daily high temperature (°C)", measure_col: axis_label(measure, True)},
                         title=f"{measure} per open day against the day's high temperature")
        fig.update_layout(showlegend=False)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        show_chart(fig, "Each dot is one open day for one store; the line shows the typical link: "
                        "upward means the measure rises on warmer days.")

    wet_limit = st.slider("Count a day as wet when it has at least this much rain or snow (mm)",
                          0.5, 10.0, 1.0, step=0.5)
    wet_df = chosen.assign(Weather=np.where(chosen["precip_mm"] >= wet_limit, "Wet days", "Dry days"))
    wet_summary = wet_df.groupby(["Store", "Weather"])[measure_col].mean().reset_index()
    fig = px.bar(wet_summary, x="Store", y=measure_col, color="Weather", barmode="group",
                 labels={measure_col: axis_label(measure, True)},
                 title=f"Average {measure.lower()} per open day: wet days compared with dry days")
    show_chart(fig, "If the wet bar is shorter than the dry bar, rain or snow hurts that store.")

    st.subheader("Which products react most to heat?")
    heat_line = st.slider("Warm day means a high of at least (°C)", 0, 30, 20)
    rows = []
    for store, group in chosen.groupby("Store"):
        warm, cool = group[group["temp"] >= heat_line], group[group["temp"] < heat_line]
        row = {"Store": store}
        for label, (column, _unit) in MEASURES.items():
            enough = len(warm) >= 5 and len(cool) >= 5 and cool[column].mean() > 0
            row[label] = round(pct_change(warm[column].mean(), cool[column].mean()), 1) if enough else None
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Each number is the % difference in the average open day when the high is at or above your "
               "chosen temperature compared with colder days (blank = too few days to say).")

# ----------------------------------------------------------------------------
# Efficiency
# ----------------------------------------------------------------------------
with tabs[4]:
    st.header("Are we running efficiently?")
    frequency_eff = st.radio("Show by", ["Weekly", "Monthly"], index=1, horizontal=True, key="eff_freq")
    per_customer = ratio_by_period(chosen, "total_sales", "customers", frequency_eff)
    fig = px.line(per_customer, x="date", y="value", color="Store",
                  labels={"date": "Date", "value": "Sales per customer ($ CAD)"},
                  title=f"Sales per customer, {frequency_eff.lower()}")
    show_chart(fig, "Higher means customers spend more per visit; summer rises are driven by ice cream.")

    per_hour = ratio_by_period(chosen, "customers", "staff_hours", frequency_eff)
    fig = px.line(per_hour, x="date", y="value", color="Store",
                  labels={"date": "Date", "value": "Customers per staff hour (customers/hour)"},
                  title=f"Customers served per staff hour, {frequency_eff.lower()}")
    show_chart(fig, "Higher means each paid hour of staff serves more people.")

    st.subheader("Do promotion days pay off?")
    promo_rows = []
    for store, group in chosen.groupby("Store"):
        promo, ordinary = group[group["promo"] == 1], group[group["promo"] == 0]
        if len(promo) < 3 or ordinary.empty:
            continue
        # Same weekday: compare each promo weekday with ordinary days on that weekday,
        # weighting by how many promo days fall on each weekday.
        weekday_means = ordinary.groupby("dow")[list(dict.fromkeys(["total_sales", "customers", measure_col]))].mean()
        counts = promo["dow"].value_counts()
        weights = counts.reindex(weekday_means.index).fillna(0)
        base = (weekday_means.mul(weights, axis=0).sum() / weights.sum()) if weights.sum() else \
            pd.Series(np.nan, index=weekday_means.columns)
        promo_rows.append({
            "Store": store, "Promo days": len(promo),
            "Total sales vs same weekday (%)": pct_change(promo["total_sales"].mean(), base["total_sales"]),
            "Customers vs same weekday (%)": pct_change(promo["customers"].mean(), base["customers"]),
            f"{measure} vs same weekday (%)": pct_change(promo[measure_col].mean(), base[measure_col])})
    if promo_rows:
        promo_table = pd.DataFrame(promo_rows)
        value_col = f"{measure} vs same weekday (%)"
        fig = px.bar(promo_table, x="Store", y=value_col, color="Store",
                     labels={value_col: f"{measure} on promo days vs ordinary days (%)"},
                     title=f"{measure}: promotion days compared with ordinary days on the same weekdays")
        fig.update_layout(showlegend=False)
        show_chart(fig, "A bar above zero means promotion days beat ordinary days of the same weekday "
                        "even after the 10% coffee discount.")
        st.dataframe(promo_table.round(1), hide_index=True, width="stretch")
    else:
        st.info("There are too few promotion days in this selection to compare.")

# ----------------------------------------------------------------------------
# 2026 forecast
# ----------------------------------------------------------------------------
with tabs[5]:
    st.header("What should we expect in 2026?")
    st.write("The forecast uses each store's own model, the 2026 opening calendar and typical weather. "
             "Change the weather below to see how a hotter, cooler or wetter summer would change it.")
    c1, c2, c3 = st.columns(3)
    temp_shift = c1.slider("Warmer or cooler than typical (°C)", -5.0, 5.0, 0.0, step=0.5)
    shift_month_names = c2.multiselect("…in these months", MONTHS, default=["Jun", "Jul", "Aug"])
    wet_shift = c3.slider("More or fewer wet days (percentage points)", -20, 20, 0, step=5)
    shift_months = tuple(MONTHS.index(m) + 1 for m in shift_month_names)
    view = st.radio("Show", ["Weekly", "Monthly"], horizontal=True, index=1, key="fc_view")
    separate = st.checkbox("Show each store separately", value=False)

    scenario = run_scenario(temp_shift, shift_months, wet_shift / 100)
    default_run = run_scenario(0.0, (), 0.0)
    scenario = scenario[scenario["store_id"].map(fc.STORE_SHORT).isin(store_names)].copy()
    default_run = default_run[default_run["store_id"].map(fc.STORE_SHORT).isin(store_names)]
    actual_2025 = history[(history["date"].dt.year == 2025)
                          & history["store_id"].map(fc.STORE_SHORT).isin(store_names)]

    total_2026 = scenario["forecast_total_sales"].sum()
    total_2025 = actual_2025["total_sales"].sum()
    default_total = default_run["forecast_total_sales"].sum()
    m1, m2, m3 = st.columns(3)
    m1.metric("2026 forecast, total sales", money(total_2026),
              delta=None if pct_change(total_2026, total_2025) is None else
              f"{pct_change(total_2026, total_2025):+.1f}% vs 2025 actual")
    m2.metric("2025 actual, total sales", money(total_2025))
    m3.metric("Effect of your weather choice", money(total_2026 - default_total),
              delta=None if default_total == 0 else f"{pct_change(total_2026, default_total):+.1f}% vs typical weather")

    # Build the table behind the chart: 2025 actual next to 2026 forecast
    scenario["Store"] = scenario["store_id"].map(fc.STORE_SHORT)
    actual = actual_2025.rename(columns={"total_sales": "value"})[["date", "Store", "value"]].copy()
    predicted = scenario.rename(columns={"forecast_total_sales": "value"})[["date", "Store", "value"]].copy()
    if view == "Monthly":
        for frame in (actual, predicted):
            frame["period"] = frame["date"].dt.month
        x_label, order = "Month", None
    else:
        for frame in (actual, predicted):
            iso = frame["date"].dt.isocalendar()
            frame["period"] = iso["week"].astype(int)
            frame["iso_year"] = iso["year"].astype(int)
        actual, predicted = actual[actual["iso_year"] == 2025], predicted[predicted["iso_year"] == 2026]
        x_label = "Week of the year (weeks run Monday to Sunday)"
    actual["Series"], predicted["Series"] = "2025 actual", "2026 forecast"
    both_series = pd.concat([actual, predicted])
    keys = ["period", "Series"] + (["Store"] if separate else [])
    plot_df = both_series.groupby(keys)["value"].sum(min_count=1).reset_index()
    if separate:
        fig = px.line(plot_df, x="period", y="value", color="Store", line_dash="Series",
                      labels={"period": x_label, "value": "Total sales ($ CAD)"},
                      title=f"2025 actual and 2026 forecast, {view.lower()} total sales")
    else:
        fig = px.line(plot_df, x="period", y="value", color="Series",
                      labels={"period": x_label, "value": "Total sales ($ CAD)"},
                      title=f"2025 actual and 2026 forecast, {view.lower()} total sales")
    if view == "Monthly":
        fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTHS)
    show_chart(fig, "Where the 2026 line sits above the 2025 line we expect more sales than last year "
                    "(part of that is the 3% price rise from 1 April).")

    combined = both_series.groupby(["period", "Series"])["value"].sum(min_count=1).unstack("Series")
    combined["Change (%)"] = (combined["2026 forecast"] / combined["2025 actual"] - 1) * 100
    combined.index.name = "Month number" if view == "Monthly" else "Week number"
    st.dataframe(combined.round({"2025 actual": 0, "2026 forecast": 0, "Change (%)": 1}),
                 width="stretch")
    st.caption("The same numbers as the chart. Weeks 1 and 53 are partial because the data stop at the end of 2025 and 2026.")

    download = scenario.assign(date=scenario["date"].dt.strftime("%Y-%m-%d"))[
        ["date", "store_id", "forecast_total_sales"]]
    st.download_button("Download this scenario as CSV", download.to_csv(index=False, float_format="%.2f"),
                       file_name="forecast_scenario.csv", mime="text/csv")

    st.subheader("How well does the model fit?")
    fits, _typical, last_price = get_models(history)
    fit_table = pd.DataFrame({
        "Store": [fc.STORE_SHORT[s] for s in fits],
        "Days used": [f["n_days"] for f in fits.values()],
        "R-squared": [round(f["r2"], 3) for f in fits.values()]})
    st.dataframe(fit_table, hide_index=True, width="stretch")
    st.write("**What R-squared means:** it is the share of the up-and-down movement in a store's daily "
             "sales (after removing price changes) that the model explains. For example 0.93 means about "
             "93% is explained by the calendar, promotions and weather, and the remaining 7% is unexplained "
             "day-to-day luck.")
    errors, naive = run_accuracy_check(history)
    error_rows = []
    for label, series_ in errors.items():
        for store_id, value in series_.items():
            error_rows.append({"Test": label, "Store": fc.STORE_SHORT[store_id], "Average weekly error (%)": round(value, 1)})
    for store_id, value in naive.items():
        error_rows.append({"Test": "Benchmark: copy the same weekday of 2024 into 2025",
                           "Store": fc.STORE_SHORT[store_id], "Average weekly error (%)": round(value, 1)})
    st.dataframe(pd.DataFrame(error_rows), hide_index=True, width="stretch")
    st.caption("Honest test: the model only saw earlier years and used typical weather, like the real forecast. "
               "The error is how far each store's weekly sales were from the forecast, on average.")

    st.subheader("How the 3% price increase is handled")
    steps_text = ", ".join(f"{rise * 100:.1f}% on {day:%d %b %Y}" for day, rise in facts["steps"].items())
    st.write(f"Menu prices rose in the past ({steps_text}, estimated from coffee spend per customer). "
             "We remove those rises from the history before fitting, forecast sales at constant 2025 prices, "
             "and then multiply by 1.03 for every day from 1 April 2026. We do not extend any sales trend "
             "that could contain past price rises, so the increase is counted only once.")

# ----------------------------------------------------------------------------
# About the data
# ----------------------------------------------------------------------------
with tabs[6]:
    st.header("About the data")
    st.write(f"The sales file has {facts['rows']:,} store-days from {first_day:%d %b %Y} to {last_day:%d %b %Y} "
             "for five stores. The data are simulated.")
    st.subheader("Closed days")
    closed = facts["closed"].rename(index=fc.STORE_SHORT).rename("Closed days").reset_index()
    closed.columns = ["Store", "Closed days"]
    st.dataframe(closed, hide_index=True)
    st.write("Closed days are recorded as zeros. We **leave them out of every average and chart**, because a "
             "closed day is not a slow day. Port Dalhousie closes from November to March, the Brock store "
             "closes on many holidays and breaks, and Niagara Falls only opened on 17 May 2024.")
    st.subheader("Missing values")
    st.write(f"**Sales and customers:** {len(facts['missing_sales'])} open days have no sales figures "
             "(listed below). We treat them as unknown, not zero: they are left out of averages and of the "
             "forecast model, so they do not drag anything down.")
    missing_sales = facts["missing_sales"].assign(Store=lambda x: x["store_id"].map(fc.STORE_SHORT))
    st.dataframe(missing_sales[["date", "Store"]].assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d")),
                 hide_index=True)
    dates = ", ".join(pd.Timestamp(d).strftime("%Y-%m-%d") for d in facts["missing_temp_days"])
    st.write(f"**Temperature:** the daily high is missing on {len(facts['missing_temp_days'])} days ({dates}). "
             "Weather is one regional series, so we filled each gap by interpolating between the days before "
             "and after.")
    st.write("**Price rises:** menu prices went up each 1 January from 2023 to 2025, so raw dollar sales "
             "partly reflect price. The forecast removes this before modelling (see the forecast page).")
