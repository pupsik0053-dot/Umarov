from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    FIGURES, TABLES, DATA_PROCESSED, REPORTS,
    load_raw, add_dep_delay, save_json,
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

df = load_raw()
source_shape = list(df.shape)
source_memory_mb = round(df.memory_usage(deep=True).sum() / 1024 ** 2, 2)
df = add_dep_delay(df)
df["Route"] = df["Origin"].astype("string") + "-" + df["Dest"].astype("string")

result = {}
result["shape"] = source_shape
result["shape_after"] = list(df.shape)
result["memory_mb"] = source_memory_mb
result["n_carriers"] = int(df["UniqueCarrier"].nunique())
result["n_tails"] = int(df["TailNum"].nunique())
result["n_origins"] = int(df["Origin"].nunique())
result["n_dests"] = int(df["Dest"].nunique())
result["n_airports"] = int(len(set(df["Origin"].dropna()) | set(df["Dest"].dropna())))
result["n_routes"] = int(df["Route"].nunique())
result["n_pairs"] = int(
    df[["Origin", "Dest"]].apply(lambda r: "-".join(sorted(r)), axis=1).nunique()
)

result["dtypes"] = [
    [col, str(dtype)] for col, dtype in df.dtypes.items()
]

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_pct": df.isna().mean() * 100,
}).sort_values("missing_pct", ascending=False)
result["missing"] = [
    [idx, int(row.missing_count), round(float(row.missing_pct), 3)]
    for idx, row in missing.iterrows()
]
missing.round(3).to_csv(TABLES / "work_01_missing.csv")

unique = pd.DataFrame({
    "unique_count": df.nunique(dropna=True),
    "missing_count": df.isna().sum(),
}).sort_values("unique_count")
result["unique"] = [
    [idx, int(row.unique_count), int(row.missing_count)]
    for idx, row in unique.iterrows()
]

carriers = (
    df.groupby("UniqueCarrier")
      .agg(
          flights=("FlightNum", "size"),
          tails=("TailNum", "nunique"),
          tail_missing_count=("TailNum", lambda s: int(s.isna().sum())),
      )
)
carriers["share_pct"] = carriers["flights"] / len(df) * 100
carriers["tail_missing_pct"] = carriers["tail_missing_count"] / carriers["flights"] * 100
carriers = carriers.sort_values("flights", ascending=False)
result["carriers"] = [
    [idx, int(row.flights), round(float(row.share_pct), 2),
     int(row.tails), int(row.tail_missing_count), round(float(row.tail_missing_pct), 3)]
    for idx, row in carriers.iterrows()
]
carriers.round(3).to_csv(TABLES / "work_01_carriers.csv")

result["top_origins"] = [
    [idx, int(v), round(v / len(df) * 100, 2)]
    for idx, v in df["Origin"].value_counts().head(10).items()
]
result["top_dests"] = [
    [idx, int(v), round(v / len(df) * 100, 2)]
    for idx, v in df["Dest"].value_counts().head(10).items()
]
result["top_routes"] = [
    [idx, int(v), round(v / len(df) * 100, 2)]
    for idx, v in df["Route"].value_counts().head(10).items()
]

describe_cols = [
    "DepDelay", "ArrDelay", "CRSElapsedTime", "ActualElapsedTime",
    "AirTime", "TaxiOut", "TaxiIn", "Distance", "FlightNum",
    "DayOfWeek", "Cancelled", "Diverted",
]
desc = df[describe_cols].describe().T
result["describe"] = [
    [idx, int(row["count"]), round(float(row["mean"]), 2), round(float(row["std"]), 2),
     round(float(row["min"]), 2), round(float(row["25%"]), 2), round(float(row["50%"]), 2),
     round(float(row["75%"]), 2), round(float(row["max"]), 2)]
    for idx, row in desc.iterrows()
]

status = pd.crosstab(df["Cancelled"], df["Diverted"], margins=True)
result["status_table"] = [[str(idx)] + [int(v) for v in row] for idx, row in status.iterrows()]
result["status_columns"] = [str(c) for c in status.columns]
result["cancelled"] = int(df["Cancelled"].sum())
result["cancelled_pct"] = round(float(df["Cancelled"].mean() * 100), 3)
result["diverted"] = int(df["Diverted"].sum())
result["diverted_pct"] = round(float(df["Diverted"].mean() * 100), 3)

fields_missing = [
    "DepTime", "ArrTime", "ActualElapsedTime", "AirTime", "ArrDelay",
    "DepDelay", "TaxiIn", "TaxiOut", "CancellationCode", "TailNum",
]
missing_by_status = (
    df.groupby(["Cancelled", "Diverted"])[fields_missing]
      .agg(lambda column: column.isna().mean() * 100)
      .round(2)
)
result["missing_by_status"] = [
    [int(idx[0]), int(idx[1])] + [round(float(v), 2) for v in row]
    for idx, row in missing_by_status.iterrows()
]

key = ["Year", "Month", "DayofMonth", "UniqueCarrier",
       "FlightNum", "Origin", "Dest", "CRSDepTime"]
key_mask = df.duplicated(subset=key, keep=False)
result["key_dups"] = int(key_mask.sum())
dups = df.loc[key_mask].sort_values(key)
result["key_dup_rows"] = []
for _, row in dups.iterrows():
    result["key_dup_rows"].append([
        int(row["Month"]), int(row["DayofMonth"]), str(row["UniqueCarrier"]),
        int(row["FlightNum"]), str(row["Origin"]), str(row["Dest"]),
        int(row["CRSDepTime"]), float(row["DepDelay"]), float(row["ArrDelay"]),
    ])

result["full_dups"] = int(df.duplicated().sum())

# Passport
passport_meta = {
    "Year": ("календарный", "integer", "год", "до рейса", "Год выполнения рейса"),
    "Month": ("календарный", "integer", "месяц 1-12", "до рейса", "Месяц выполнения"),
    "DayofMonth": ("календарный", "integer", "день 1-31", "до рейса", "День месяца"),
    "DayOfWeek": ("календарный", "integer", "1-7 (Пн-Вс)", "до рейса", "День недели"),
    "DepTime": ("фактическое время", "float", "HHMM", "после отправления", "Не обычное число; 2400 = 00:00 следующих суток"),
    "CRSDepTime": ("плановое время", "integer", "HHMM", "до рейса", "Плановое время отправления"),
    "ArrTime": ("фактическое время", "float", "HHMM", "после прибытия", "Отсутствует у отменённых рейсов"),
    "CRSArrTime": ("плановое время", "integer", "HHMM", "до рейса", "Плановое время прибытия"),
    "UniqueCarrier": ("идентификатор", "string", "код IATA", "до рейса", "Перевозчик"),
    "FlightNum": ("идентификатор", "integer", "номер", "до рейса", "Номер рейса; не количественный признак"),
    "TailNum": ("идентификатор", "string", "бортовой номер", "при назначении ВС", "Почти полностью заполнен"),
    "ActualElapsedTime": ("фактическая продолжительность", "float", "мин", "после прибытия", "Отсутствует у отменённых"),
    "CRSElapsedTime": ("плановая продолжительность", "float", "мин", "до рейса", "Есть 3 неположительных значения"),
    "AirTime": ("фактическая продолжительность", "float", "мин", "после прибытия", "Время в воздухе"),
    "ArrDelay": ("результативный", "float", "мин", "после прибытия", "Может быть отрицательной"),
    "DepDelay": ("результативный", "float", "мин", "после отправления", "Исходное поле; пропуски у отменённых и части перенаправленных"),
    "Origin": ("идентификатор", "string", "код IATA", "до рейса", "Аэропорт отправления"),
    "Dest": ("идентификатор", "string", "код IATA", "до рейса", "Аэропорт назначения"),
    "Distance": ("количественный", "integer", "миля", "до рейса", "Расстояние по маршруту"),
    "TaxiIn": ("фактическая продолжительность", "float", "мин", "после прибытия", "Руление после посадки"),
    "TaxiOut": ("фактическая продолжительность", "float", "мин", "после отправления", "Руление перед взлётом"),
    "Cancelled": ("результативный", "integer", "0/1", "после решения об отмене", "Признак отмены"),
    "CancellationCode": ("результативный", "string", "A/B/C/D/N", "после отмены", "N — рейс не отменён"),
    "Diverted": ("результативный", "integer", "0/1", "после прибытия", "Признак перенаправления"),
    "CarrierDelay": ("результативный", "float", "мин", "после прибытия", "Причина указывается не для всех задержек"),
    "WeatherDelay": ("результативный", "float", "мин", "после прибытия", "То же"),
    "NASDelay": ("результативный", "float", "мин", "после прибытия", "То же"),
    "SecurityDelay": ("результативный", "float", "мин", "после прибытия", "То же"),
    "LateAircraftDelay": ("результативный", "float", "мин", "после прибытия", "То же"),
}
missing_map = dict(zip(missing.index, missing["missing_pct"]))
passport = []
for field, (kind, dtype, unit, moment, comment) in passport_meta.items():
    passport.append([
        field, kind, dtype, unit, moment, round(float(missing_map.get(field, 0)), 2), comment
    ])
result["passport"] = passport

# Figures
fig, ax = plt.subplots(figsize=(9, 5))
top = carriers.head(12).iloc[::-1]
ax.barh(top.index, top["flights"], color="#3b6ea5")
for i, (idx, row) in enumerate(top.iterrows()):
    ax.text(row["flights"] + 1500, i, f"{row['share_pct']:.1f}%", va="center", fontsize=9)
ax.set_xlabel("Число рейсов, ед.")
ax.set_ylabel("Перевозчик")
ax.set_title("Число рейсов по перевозчикам (12 крупнейших)")
ax.set_xlim(0, top["flights"].max() * 1.15)
fig.savefig(FIGURES / "fig_01_carriers.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
ms = missing[missing["missing_pct"] > 0].sort_values("missing_pct")
ax.barh(ms.index, ms["missing_pct"], color="#b5651d")
ax.set_xlabel("Доля пропусков, %")
ax.set_ylabel("Поле")
ax.set_title("Доля пропусков по полям (только поля с пропусками)")
for i, (idx, row) in enumerate(ms.iterrows()):
    ax.text(row["missing_pct"] + 0.4, i, f"{row['missing_pct']:.2f}%", va="center", fontsize=9)
fig.savefig(FIGURES / "fig_01_missing.png")
plt.close(fig)

df.to_parquet(DATA_PROCESSED / "flights_2008_audited.parquet", index=False)
save_json(result, REPORTS / "work_01.json")
print("work 01 done", result["shape"], result["memory_mb"], "MB")
print("carriers", len(result["carriers"]), "key dups", result["key_dups"])
