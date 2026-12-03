import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    FIGURES, TABLES, DATA_PROCESSED, REPORTS,
    validate_hhmm, hhmm_to_minutes, hhmm_day_shift, save_json,
)

plt.rcParams.update({
    "figure.figsize": (10, 5),
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

df = pd.read_parquet(DATA_PROCESSED / "flights_2008_audited.parquet")
result = {}

df["FlightDate"] = pd.to_datetime(
    {
        "year": pd.to_numeric(df["Year"], errors="coerce"),
        "month": pd.to_numeric(df["Month"], errors="coerce"),
        "day": pd.to_numeric(df["DayofMonth"], errors="coerce"),
    },
    errors="coerce",
)
result["invalid_dates"] = int(df["FlightDate"].isna().sum())
result["date_min"] = df["FlightDate"].min().strftime("%d.%m.%Y")
result["date_max"] = df["FlightDate"].max().strftime("%d.%m.%Y")

df["CalculatedDayOfWeek"] = df["FlightDate"].dt.dayofweek + 1
df["DayOfWeekMismatch"] = df["CalculatedDayOfWeek"] != df["DayOfWeek"]
result["dow_mismatch"] = int(df["DayOfWeekMismatch"].sum())

time_columns = ["CRSDepTime", "CRSArrTime", "DepTime", "ArrTime"]
validation = []
for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    validation.append({
        "column": column,
        "missing": int(df[column].isna().sum()),
        "invalid": int((~valid_mask).sum()),
        "value_2400": int((df[column] == 2400).sum()),
        "min": float(pd.to_numeric(df[column], errors="coerce").min()),
        "max": float(pd.to_numeric(df[column], errors="coerce").max()),
    })
result["time_validation"] = validation

invalid_examples = {}
for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    invalid_examples[column] = int((~valid_mask).sum())
result["invalid_total"] = sum(invalid_examples.values())

for column in time_columns:
    df[column + "_Minutes"] = hhmm_to_minutes(df[column])
    df[column + "_DayShift"] = hhmm_day_shift(df[column])

df["ScheduledDepartureDateTime"] = (
    df["FlightDate"]
    + pd.to_timedelta(df["CRSDepTime_DayShift"], unit="D")
    + pd.to_timedelta(df["CRSDepTime_Minutes"], unit="m")
)
df["ScheduledArrivalDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"]
    + pd.to_timedelta(df["CRSElapsedTime"], unit="m")
)

df["ScheduledDepartureHour"] = (df["CRSDepTime_Minutes"] // 60).astype("Int64")
period_labels = ["Ночь", "Утро", "День", "Вечер"]
df["ScheduledDeparturePeriod"] = pd.cut(
    df["ScheduledDepartureHour"].astype("float"),
    bins=[-1, 5, 11, 17, 23],
    labels=period_labels,
)
result["period_counts"] = [
    [str(idx), int(v), round(v / len(df) * 100, 2)]
    for idx, v in df["ScheduledDeparturePeriod"].value_counts().reindex(period_labels).items()
]

df["IsWeekend"] = df["DayOfWeek"].isin([6, 7])
weekend_crosstab = pd.crosstab(df["DayOfWeek"], df["IsWeekend"])
result["weekend_crosstab"] = [
    [int(idx), int(row[False]), int(row[True])] for idx, row in weekend_crosstab.iterrows()
]
result["weekend_share"] = round(float(df["IsWeekend"].mean() * 100), 2)

departure_hour_fractional = df["CRSDepTime_Minutes"] / 60
df["DepartureHourSin"] = np.sin(2 * np.pi * departure_hour_fractional / 24)
df["DepartureHourCos"] = np.cos(2 * np.pi * departure_hour_fractional / 24)
df["DayOfWeekSin"] = np.sin(2 * np.pi * (df["DayOfWeek"] - 1) / 7)
df["DayOfWeekCos"] = np.cos(2 * np.pi * (df["DayOfWeek"] - 1) / 7)

cyclical_columns = ["DepartureHourSin", "DepartureHourCos", "DayOfWeekSin", "DayOfWeekCos"]
result["cyclical"] = [
    [col, round(float(df[col].min()), 4), round(float(df[col].max()), 4)]
    for col in cyclical_columns
]

df["ActualDepartureDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"]
    + pd.to_timedelta(df["DepDelay"], unit="m")
)
calculated_actual_dep_minutes = (
    df["ActualDepartureDateTimeCalculated"].dt.hour * 60
    + df["ActualDepartureDateTimeCalculated"].dt.minute
)
raw_difference = (calculated_actual_dep_minutes - df["DepTime_Minutes"]).abs()
df["DepTimeDifferenceModuloDay"] = np.minimum(raw_difference, 1440 - raw_difference)
dep_diff = df["DepTimeDifferenceModuloDay"].dropna()
result["dep_time_diff"] = {
    "count": int(dep_diff.count()),
    "max": round(float(dep_diff.max()), 2),
    "over_1": int((dep_diff > 1).sum()),
    "over_1_pct": round(float((dep_diff > 1).mean() * 100), 3),
    "mean": round(float(dep_diff.mean()), 3),
}

df = df.sort_values(
    ["ScheduledDepartureDateTime", "UniqueCarrier", "FlightNum"]
).reset_index(drop=True)

# Variant 1: intraday structure
hour_counts = (
    df.groupby("ScheduledDepartureHour", observed=True)
      .size()
      .reindex(range(24), fill_value=0)
      .astype(int)
)
result["hour_counts"] = [[int(h), int(v), round(v / len(df) * 100, 2)] for h, v in hour_counts.items()]
result["peak_hour"] = int(hour_counts.idxmax())
result["peak_hour_flights"] = int(hour_counts.max())
result["min_hour"] = int(hour_counts.idxmin())
result["min_hour_flights"] = int(hour_counts.min())

days = df[["FlightDate", "IsWeekend"]].drop_duplicates()
n_weekday_days = int((~days["IsWeekend"]).sum())
n_weekend_days = int(days["IsWeekend"].sum())
result["n_weekday_days"] = n_weekday_days
result["n_weekend_days"] = n_weekend_days

by_type = (
    df.groupby(["ScheduledDepartureHour", "IsWeekend"], observed=True)
      .size()
      .unstack(fill_value=0)
      .reindex(range(24), fill_value=0)
)
by_type.columns = ["weekday", "weekend"]
by_type["weekday_per_day"] = by_type["weekday"] / n_weekday_days
by_type["weekend_per_day"] = by_type["weekend"] / n_weekend_days
result["hour_by_type"] = [
    [int(h), int(row["weekday"]), int(row["weekend"]),
     round(float(row["weekday_per_day"]), 1), round(float(row["weekend_per_day"]), 1)]
    for h, row in by_type.iterrows()
]
result["weekday_total"] = int(by_type["weekday"].sum())
result["weekend_total"] = int(by_type["weekend"].sum())
result["weekday_peak_hour"] = int(by_type["weekday"].idxmax())
result["weekend_peak_hour"] = int(by_type["weekend"].idxmax())
result["weekday_peak_per_day"] = round(float(by_type["weekday_per_day"].max()), 1)
result["weekend_peak_per_day"] = round(float(by_type["weekend_per_day"].max()), 1)

# share of departures in 6-21 hours
result["daytime_share"] = round(float(df["ScheduledDepartureHour"].between(6, 21).mean() * 100), 2)
result["night_share"] = round(float((df["ScheduledDepartureHour"] < 6).mean() * 100), 2)

pd.DataFrame(result["hour_by_type"], columns=[
    "hour", "weekday_flights", "weekend_flights", "weekday_per_day", "weekend_per_day"
]).to_csv(TABLES / "work_02_hours.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(hour_counts.index, hour_counts.values, color="#3b6ea5")
ax.set_xticks(range(0, 24))
ax.set_xlabel("Плановый час отправления, ч")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Распределение плановых отправлений по часам суток")
ax.axvline(result["peak_hour"], color="#c0392b", linestyle="--", linewidth=1,
           label=f"Максимум: {result['peak_hour']}:00")
ax.legend()
fig.savefig(FIGURES / "fig_02_hours.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(by_type.index, by_type["weekday_per_day"], marker="o", label="Рабочие дни")
ax.plot(by_type.index, by_type["weekend_per_day"], marker="s", label="Выходные дни")
ax.set_xticks(range(0, 24))
ax.set_xlabel("Плановый час отправления, ч")
ax.set_ylabel("Среднее число отправлений в день, ед.")
ax.set_title("Внутрисуточная интенсивность: рабочие и выходные дни")
ax.legend()
fig.savefig(FIGURES / "fig_02_weekday_weekend.png")
plt.close(fig)

df.to_parquet(DATA_PROCESSED / "flights_2008_time_processed.parquet", index=False)
save_json(result, REPORTS / "work_02.json")
print("work 02 done", len(df), "peak", result["peak_hour"], "min", result["min_hour"])
print("dep diff max", result["dep_time_diff"])
print("weekday/weekend days", n_weekday_days, n_weekend_days)
