import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES, TABLES, DATA_PROCESSED, REPORTS, save_json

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

df = pd.read_parquet(DATA_PROCESSED / "flights_2008_time_processed.parquet")
result = {"rows": len(df)}

completed_mask = (df["Cancelled"] == 0) & (df["Diverted"] == 0)
cancelled_mask = df["Cancelled"] == 1
diverted_mask = df["Diverted"] == 1

quality_results = []


def register_check(check_name, mask, severity, description):
    mask = mask.fillna(False).astype(bool)
    quality_results.append({
        "check": check_name,
        "severity": severity,
        "violations": int(mask.sum()),
        "share_percent": round(float(mask.mean() * 100), 4),
        "description": description,
    })
    return mask


invalid_month = register_check(
    "invalid_month", ~df["Month"].between(1, 12), "error", "Месяц вне диапазона 1-12")
invalid_dow = register_check(
    "invalid_day_of_week", ~df["DayOfWeek"].between(1, 7), "error", "День недели вне диапазона 1-7")
invalid_dom = register_check(
    "invalid_day_of_month", ~df["DayofMonth"].between(1, 31), "error", "День месяца вне диапазона 1-31")
invalid_cancelled = register_check(
    "invalid_cancelled", ~df["Cancelled"].isin([0, 1]), "error", "Cancelled должно принимать 0 или 1")
invalid_diverted = register_check(
    "invalid_diverted", ~df["Diverted"].isin([0, 1]), "error", "Diverted должно принимать 0 или 1")

invalid_distance = register_check(
    "invalid_distance", df["Distance"].notna() & (df["Distance"] <= 0), "error",
    "Расстояние должно быть положительным")
invalid_crs_elapsed = register_check(
    "invalid_scheduled_elapsed", df["CRSElapsedTime"].notna() & (df["CRSElapsedTime"] <= 0), "error",
    "Плановая продолжительность должна быть положительной")
invalid_actual_elapsed = register_check(
    "invalid_actual_elapsed", df["ActualElapsedTime"].notna() & (df["ActualElapsedTime"] <= 0), "error",
    "Фактическая продолжительность должна быть положительной")
invalid_air_time = register_check(
    "invalid_air_time", df["AirTime"].notna() & (df["AirTime"] <= 0), "error",
    "Время в воздухе должно быть положительным")
negative_taxi_in = register_check(
    "negative_taxi_in", df["TaxiIn"].notna() & (df["TaxiIn"] < 0), "error", "TaxiIn не может быть отрицательным")
negative_taxi_out = register_check(
    "negative_taxi_out", df["TaxiOut"].notna() & (df["TaxiOut"] < 0), "error", "TaxiOut не может быть отрицательным")

same_airport = register_check(
    "same_origin_destination",
    df["Origin"].notna() & df["Dest"].notna() & (df["Origin"] == df["Dest"]),
    "warning", "Аэропорт отправления совпадает с аэропортом назначения")
missing_origin = register_check(
    "missing_origin", df["Origin"].isna(), "error", "Отсутствует аэропорт отправления")
missing_dest = register_check(
    "missing_destination", df["Dest"].isna(), "error", "Отсутствует аэропорт назначения")
missing_tail = register_check(
    "missing_tailnum", df["TailNum"].isna(), "warning", "Отсутствует бортовой номер")

df["ElapsedBalance"] = df["ActualElapsedTime"] - (df["TaxiOut"] + df["AirTime"] + df["TaxiIn"])
eb_violation = register_check(
    "elapsed_balance_violation",
    completed_mask & df["ElapsedBalance"].notna() & (df["ElapsedBalance"].abs() > 2),
    "warning", "Фактическая продолжительность не согласуется с AirTime, TaxiOut и TaxiIn")

df["DelayBalance"] = df["ArrDelay"] - (
    df["DepDelay"] + df["ActualElapsedTime"] - df["CRSElapsedTime"]
)
db_violation = register_check(
    "delay_balance_violation",
    completed_mask & df["DelayBalance"].notna() & (df["DelayBalance"].abs() > 2),
    "warning", "ArrDelay не согласуется с DepDelay и продолжительностью рейса")

cancelled_with_arrival = register_check(
    "cancelled_with_arrival_time", cancelled_mask & df["ArrTime"].notna(), "warning",
    "У отменённого рейса указано фактическое время прибытия")
cancelled_with_air = register_check(
    "cancelled_with_air_time", cancelled_mask & df["AirTime"].notna(), "warning",
    "У отменённого рейса указано время в воздухе")
cancelled_without_code = register_check(
    "cancelled_without_code", cancelled_mask & df["CancellationCode"].isna(), "warning",
    "У отменённого рейса отсутствует код причины")
noncancelled_with_code = register_check(
    "noncancelled_with_code",
    (df["Cancelled"] == 0) & df["CancellationCode"].isin(["A", "B", "C", "D"]),
    "warning", "Код отмены A-D указан у неотменённого рейса")
cancelled_with_dep = register_check(
    "cancelled_with_departure_time", cancelled_mask & df["DepTime"].notna(), "warning",
    "У отменённого рейса указано фактическое время отправления")

diverted_with_delay = register_check(
    "diverted_with_arrival_delay", diverted_mask & df["ArrDelay"].notna(), "information",
    "У перенаправленного рейса заполнена ArrDelay")
cancelled_and_diverted = register_check(
    "cancelled_and_diverted", cancelled_mask & diverted_mask, "warning",
    "Рейс одновременно помечен отменённым и перенаправленным")

delay_reason_columns = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
negative_reason = register_check(
    "negative_delay_reason", (df[delay_reason_columns] < 0).any(axis=1), "error",
    "Компонента причины задержки не может быть отрицательной")

full_duplicates = register_check(
    "full_duplicates", df.duplicated(keep=False), "warning", "Полностью повторяющиеся строки")
key_columns = ["Year", "Month", "DayofMonth", "UniqueCarrier", "FlightNum", "Origin", "Dest", "CRSDepTime"]
key_duplicates = register_check(
    "possible_key_duplicates", df.duplicated(subset=key_columns, keep=False), "warning",
    "Повтор по предполагаемому составному ключу")

extreme_dep = register_check(
    "extreme_departure_delay", df["DepDelay"].notna() & (df["DepDelay"].abs() > 24 * 60), "warning",
    "Модуль задержки отправления превышает 24 часа")
extreme_arr = register_check(
    "extreme_arrival_delay", df["ArrDelay"].notna() & (df["ArrDelay"].abs() > 24 * 60), "warning",
    "Модуль задержки прибытия превышает 24 часа")
extreme_taxi = register_check(
    "extreme_taxi_out", df["TaxiOut"].notna() & (df["TaxiOut"] > 180), "warning",
    "Время TaxiOut превышает 180 минут")

severity_order = {"error": 0, "warning": 1, "information": 2}
quality_table = pd.DataFrame(quality_results)
quality_table["severity_order"] = quality_table["severity"].map(severity_order)
quality_table = quality_table.sort_values(
    ["severity_order", "violations"], ascending=[True, False]
).drop(columns="severity_order")
result["checks"] = quality_table.to_dict(orient="records")
quality_table.to_csv(TABLES / "work_03_quality_checks.csv", index=False, encoding="utf-8-sig")

result["error_checks"] = int((quality_table["severity"] == "error").sum())
result["warning_checks"] = int((quality_table["severity"] == "warning").sum())
result["total_violation_rows"] = int(
    quality_table.loc[quality_table["severity"] == "error", "violations"].sum()
)

# Elapsed balance (variant 1)
eb = df.loc[completed_mask, "ElapsedBalance"].dropna()
result["elapsed_balance"] = {
    "count": int(eb.count()),
    "mean": round(float(eb.mean()), 6),
    "std": round(float(eb.std()), 6),
    "min": float(eb.min()),
    "p01": float(eb.quantile(0.01)),
    "p05": float(eb.quantile(0.05)),
    "p95": float(eb.quantile(0.95)),
    "p99": float(eb.quantile(0.99)),
    "max": float(eb.max()),
    "zero_count": int((eb == 0).sum()),
    "zero_share": round(float((eb == 0).mean() * 100), 4),
    "within_1": round(float((eb.abs() <= 1).mean() * 100), 4),
    "within_2": round(float((eb.abs() <= 2).mean() * 100), 4),
    "within_5": round(float((eb.abs() <= 5).mean() * 100), 4),
    "gt2": int((eb.abs() > 2).sum()),
}

# Block time deviation as a meaningful substitute
block_dev = (df["ActualElapsedTime"] - df["CRSElapsedTime"])
result["block_deviation"] = {
    "count": int(block_dev.loc[completed_mask].count()),
    "mean": round(float(block_dev.loc[completed_mask].mean()), 2),
    "median": round(float(block_dev.loc[completed_mask].median()), 2),
    "std": round(float(block_dev.loc[completed_mask].std()), 2),
    "min": float(block_dev.loc[completed_mask].min()),
    "max": float(block_dev.loc[completed_mask].max()),
    "p05": float(block_dev.loc[completed_mask].quantile(0.05)),
    "p95": float(block_dev.loc[completed_mask].quantile(0.95)),
    "negative_share": round(float((block_dev.loc[completed_mask] < 0).mean() * 100), 2),
    "zero_share": round(float((block_dev.loc[completed_mask] == 0).mean() * 100), 2),
}

delay_balance = df.loc[completed_mask, "DelayBalance"].dropna()
result["delay_balance"] = {
    "count": int(delay_balance.count()),
    "mean": round(float(delay_balance.mean()), 4),
    "std": round(float(delay_balance.std()), 4),
    "min": float(delay_balance.min()),
    "max": float(delay_balance.max()),
    "non_zero": int((delay_balance != 0).sum()),
    "gt2": int((delay_balance.abs() > 2).sum()),
    "p01": float(delay_balance.quantile(0.01)),
    "p99": float(delay_balance.quantile(0.99)),
}

# Cancelled and diverted
result["cancelled"] = {
    "count": int(cancelled_mask.sum()),
    "with_arr_time": int((cancelled_mask & df["ArrTime"].notna()).sum()),
    "with_air_time": int((cancelled_mask & df["AirTime"].notna()).sum()),
    "with_dep_time": int((cancelled_mask & df["DepTime"].notna()).sum()),
    "codes": {str(k): int(v) for k, v in df.loc[cancelled_mask, "CancellationCode"].value_counts(dropna=False).items()},
}
result["diverted"] = {
    "count": int(diverted_mask.sum()),
    "with_arr_delay": int((diverted_mask & df["ArrDelay"].notna()).sum()),
    "with_arr_time": int((diverted_mask & df["ArrTime"].notna()).sum()),
    "with_actual_elapsed": int((diverted_mask & df["ActualElapsedTime"].notna()).sum()),
}
result["duplicates"] = {
    "full_rows": int(df.duplicated(keep=False).sum()),
    "key_rows": int(df.duplicated(subset=key_columns, keep=False).sum()),
}

# Quality flags
df["HasCriticalError"] = (
    invalid_month | invalid_dow | invalid_dom | invalid_cancelled | invalid_diverted
    | invalid_distance | invalid_crs_elapsed | invalid_actual_elapsed | invalid_air_time
    | negative_taxi_in | negative_taxi_out | missing_origin | missing_dest | negative_reason
)
df["HasQualityWarning"] = (
    same_airport | eb_violation | db_violation | cancelled_with_arrival
    | cancelled_with_air | cancelled_without_code | noncancelled_with_code
    | cancelled_with_dep | cancelled_and_diverted | full_duplicates | key_duplicates
    | extreme_dep | extreme_arr | extreme_taxi | missing_tail
)
result["flags"] = {
    "critical": int(df["HasCriticalError"].sum()),
    "warning": int(df["HasQualityWarning"].sum()),
    "critical_or_warning": int((df["HasCriticalError"] | df["HasQualityWarning"]).sum()),
}

analysis_df = df.loc[
    completed_mask
    & df["ArrDelay"].notna()
    & df["DepDelay"].notna()
    & ~df["HasCriticalError"]
].copy()
result["analysis_rows"] = int(len(analysis_df))
result["analysis_excluded"] = int(len(df) - len(analysis_df))

# Variant 1: by carrier
by_carrier = (
    df.loc[completed_mask]
      .assign(BlockDeviation=lambda frame: frame["ActualElapsedTime"] - frame["CRSElapsedTime"])
      .groupby("UniqueCarrier")
      .agg(
          flights=("FlightNum", "size"),
          eb_mean=("ElapsedBalance", "mean"),
          eb_zero_share=("ElapsedBalance", lambda s: (s == 0).mean() * 100),
          eb_gt2=("ElapsedBalance", lambda s: (s.abs() > 2).mean() * 100),
          block_mean=("BlockDeviation", "mean"),
          block_median=("BlockDeviation", "median"),
          block_negative=("BlockDeviation", lambda s: (s < 0).mean() * 100),
      )
      .sort_values("flights", ascending=False)
)
result["variant_carriers"] = [
    [idx, int(row.flights), round(float(row.eb_mean), 3), round(float(row.eb_zero_share), 2),
     round(float(row.eb_gt2), 3), round(float(row.block_mean), 2),
     round(float(row.block_median), 2), round(float(row.block_negative), 2)]
    for idx, row in by_carrier.iterrows()
]
by_carrier.round(2).to_csv(TABLES / "work_03_carriers.csv", encoding="utf-8-sig")

result["journal"] = [
    [1, "Неположительная плановая продолжительность (CRSElapsedTime <= 0)", int(invalid_crs_elapsed.sum()),
     "Исключить из аналитической выборки", "Нельзя рассчитать плановую временную метку"],
    [2, "Отменённые рейсы без ArrTime/ArrDelay", int(cancelled_mask.sum()),
     "Сохранить в основной таблице, исключить из анализа задержек", "Структурный пропуск"],
    [3, "Перенаправленные рейсы без ArrDelay", int(diverted_mask.sum()),
     "Исключить из анализа задержек", "Иной эксплуатационный исход рейса"],
    [4, "Полные дубликаты", int(df.duplicated(keep=False).sum()),
     "Пометить, не удалять автоматически", "Возможна повторная публикация; требуется сверка"],
    [5, "Повтор по составному ключу", int(df.duplicated(subset=key_columns, keep=False).sum()),
     "Пометить", "Совпадает с полным дубликатом"],
    [6, "Задержка отправления более 24 часов", int(extreme_dep.sum()),
     "Сохранить, пометить", "Редкое, но логически возможное событие"],
    [7, "TaxiOut более 180 минут", int(extreme_taxi.sum()),
     "Сохранить, пометить", "Возможны нерегулярные условия; порог исследовательский"],
    [8, "Отменённые рейсы с указанным DepTime", int(cancelled_with_dep.sum()),
     "Сохранить, пометить", "Особенность публикации набора"],
    [9, "Пропуски причин задержки", int(df[delay_reason_columns].isna().all(axis=1).sum()),
     "Не заполнять нулями", "Причины публикуются не для всех рейсов"],
]

df.to_parquet(DATA_PROCESSED / "flights_2008_quality_checked.parquet", index=False)
analysis_df.to_parquet(DATA_PROCESSED / "flights_2008_analysis_sample.parquet", index=False)

# Figures
fig, ax = plt.subplots(figsize=(10, 5))
block = block_dev.loc[completed_mask].dropna()
low, high = block.quantile(0.01), block.quantile(0.99)
ax.hist(block.clip(low, high), bins=80, color="#3b6ea5", edgecolor="white")
ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1.5, label="Совпадение с планом")
ax.set_xlabel("Отклонение фактической продолжительности от плановой, мин")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Отклонение фактической продолжительности от плановой (диапазон 1-99 %)")
ax.legend()
fig.savefig(FIGURES / "fig_03_block_deviation.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
taxi = df.loc[completed_mask, "TaxiOut"].dropna()
ax.hist(taxi.clip(0, taxi.quantile(0.99)), bins=60, color="#b5651d", edgecolor="white")
ax.axvline(180, color="#c0392b", linestyle="--", linewidth=1.5, label="Порог 180 мин")
ax.set_xlabel("Время руления перед взлётом (TaxiOut), мин")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Распределение времени руления перед взлётом (диапазон до 99-го процентиля)")
ax.legend()
fig.savefig(FIGURES / "fig_03_taxi_out.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
nonzero = quality_table[quality_table["violations"] > 0].sort_values("violations")
labels = nonzero["check"].replace({
    "missing_tailnum": "Отсутствует бортовой номер",
    "cancelled_with_departure_time": "Отменённый рейс с временем отправления",
    "extreme_taxi_out": "TaxiOut больше 180 минут",
    "invalid_scheduled_elapsed": "Неположительная плановая продолжительность",
})
ax.barh(labels, nonzero["violations"], color="#3b6ea5")
ax.set_xscale("log")
ax.set_xlabel("Число нарушений, строк (логарифмическая шкала)")
ax.set_ylabel("Проверка")
ax.set_title("Проверки качества с ненулевым числом нарушений")
for i, value in enumerate(nonzero["violations"]):
    ax.text(value * 1.15, i, str(int(value)), va="center", fontsize=9)
fig.savefig(FIGURES / "fig_03_checks.png")
plt.close(fig)

save_json(result, REPORTS / "work_03.json")
print("work 03 done; checks:", len(quality_table), "analysis:", len(analysis_df))
print(quality_table[["check", "severity", "violations"]].to_string(index=False))
