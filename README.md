# Gull & Grind Sales Dashboard

A Streamlit app that lets a head-office analyst explore four years of daily sales for the five Gull & Grind shops and see a sales forecast for every store and day of 2026. The data are simulated.

**Run it**

```
pip install -r requirements.txt
streamlit run app.py
```

## What the app does

- Shows how each store is doing and how it compares with a year earlier.
- Shows when the shops are busy or quiet (weekday, month, holiday, festival, Brock session).
- Shows how weather affects customers and sales, store by store and product by product.
- Tracks efficiency (sales per customer, customers per staff hour) and checks whether promotion days pay off.
- Forecasts 2026 total sales by store and by week or month, with a weather "what if" control.

## How to use each page

The sidebar controls apply to every page: choose **stores**, a **date range** and the **measure** (customers, total sales, coffee, ice-cream or food sales). The default dates are the last year of data, so the first screen compares 2025 with 2024.

- **Overview**: four headline numbers with their change vs a year earlier (compared on the same dates, open days only), a bar chart by store and a map.
- **Trends**: choose daily, weekly or monthly totals; one line per store.
- **Patterns**: pick day of week, month, holiday, festival or Brock session to compare the average open day.
- **Weather**: scatter of the measure against temperature for each store (with a temperature slider), wet vs dry days (with a rain slider), and a table of which products react most to warm days.
- **Efficiency**: sales per customer and customers per staff hour over time, and promotion days vs ordinary days on the same weekdays.
- **2026 forecast**: 2025 actual next to the 2026 forecast (weekly or monthly, chart and table), sliders for a warmer/cooler or wetter/drier summer, model fit, accuracy check and the price-increase explanation. A button downloads the current scenario as a CSV.
- **About the data**: closed days, missing values and what was done about them.

## Forecast method and model fit

Each store has its **own regression** (the stores behave like different businesses). It explains the logarithm of daily sales on day of week, month, holiday, festival, promotion, Brock session, the day's high temperature and the chance of a wet day. Only open days are used. Because stores change over time, recent days count more (weights halve every 365 days) and the forecast is re-centred on each store's last 90 days. Closed days in the 2026 calendar get a forecast of zero. By default, each 2026 day uses the average temperature and share of wet days for that time of year in 2022-2025.

**Fit.** R-squared of the daily regressions: Downtown 0.79, Port Dalhousie 0.93, Niagara-on-the-Lake 0.93, Brock Campus 0.95, Niagara Falls 0.94. In plain words, the model explains that share of each store's day-to-day movement in sales; the rest is unexplained luck. **Accuracy check:** pretending it was the end of 2024 and forecasting 2025 with typical weather, the average weekly error for the four older stores was 7.8% (Downtown 5.3%, Port Dalhousie 11.1%, Niagara-on-the-Lake 7.4%, Brock Campus 7.5%), against 11.8% for copying the same weekday of the previous year. Niagara Falls (trained to June 2025, tested July-December 2025) was 8.0%. Port Dalhousie is hardest because its sales depend most on summer weather, which is not known in advance.

**Price increase.** Menu prices also rose each 1 January from 2023 to 2025 (about 6.2%, 4.3% and 3.2%, estimated from coffee spend per customer). History is converted to constant prices before fitting, the model forecasts at 2025 prices, and the 3% increase is then applied only to days from 1 April 2026. No sales trend is extended, so the increase is counted once.

## Closed days and missing values

- Closed days are recorded as zeros in the data. They are left out of all averages and charts.
- 8 open days have missing sales and customers; they are treated as unknown (not zero) and left out of averages and of the model.
- The daily high temperature is missing on 6 dates; the weather series is regional, so these were filled by interpolating between neighbouring days.

## AI-use statement

I used Claude to help plan and the forecasting functions, and to draft this README. I reviewed the code and can explain it.
