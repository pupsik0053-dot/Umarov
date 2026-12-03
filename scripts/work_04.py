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

df = pd.read_parquet(DATA_PROCESSED / "flights_2008_analysis_sample.parquet")
result = {"rows": len(df)}

result["status_check"] = df[["Cancelled", "Diverted"]].value_counts().reset_index(name="count").values.tolist()
result["missing_delays"] = {
    "DepDelay": int(df["DepDelay"].isna().sum()),
    "ArrDelay": int(df["ArrDelay"].isna().sum()),
}

delay_columns = ["DepDelay", "ArrDelay"]
percentiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
basic = df[delay_columns].describe(percentiles=percentiles).T
basic_rows = []
for idx, row in basic.iterrows():
    basic_rows.append([
        idx, int(row["count"]), round(float(row["mean"]), 2), round(float(row["std"]), 2),
        round(float(row["min"]), 2),
        *[round(float(row[f"{int(p*100)}%"]), 2) for p in percentiles],
        round(float(row["max"]), 2),
    ])
result["basic_stats"] = basic_rows
result["basic_columns"] = ["Показатель", "N", "Среднее", "Ст. откл.", "Мин.",
                           "1%", "5%", "10%", "25%", "50%", "75%", "90%", "95%", "99%", "Макс."]

extended_rows = []
for col in delay_columns:
    s = df[col].dropna()
    q25, q75 = s.quantile(0.25), s.quantile(0.75)
    extended_rows.append([
        col, int(s.count()), round(float(s.mean()), 2), round(float(s.median()), 2),
        round(float(s.var()), 2), round(float(s.std()), 2), float(s.min()), float(s.max()),
        float(s.max() - s.min()), round(float(q25), 2), round(float(q75), 2),
        round(float(q75 - q25), 2), round(float(s.skew()), 2), round(float(s.kurt()), 2),
        round(float(s.std() / s.mean() * 100), 2),
    ])
result["extended_stats"] = extended_rows
result["extended_columns"] = ["Показатель", "N", "Среднее", "Медиана", "Дисперсия", "Ст. откл.",
                              "Мин.", "Макс.", "Размах", "Q1", "Q3", "IQR", "Асимметрия",
                              "Эксцесс", "CV, %"]

thresholds = [0, 15, 30, 60, 120, 180]
threshold_rows = []
for threshold in thresholds:
    threshold_rows.append([
        threshold,
        int((df["DepDelay"] >= threshold).sum()),
        round(float((df["DepDelay"] >= threshold).mean() * 100), 2),
        int((df["ArrDelay"] >= threshold).sum()),
        round(float((df["ArrDelay"] >= threshold).mean() * 100), 2),
    ])
result["thresholds"] = threshold_rows

labels = ["Раньше расписания (<0)", "0-14 мин", "15-59 мин", "60-179 мин", "180 мин и более"]
bins = [-np.inf, 0, 15, 60, 180, np.inf]
dep_status = pd.cut(df["DepDelay"], bins=bins, labels=labels, right=False)
arr_status = pd.cut(df["ArrDelay"], bins=bins, labels=labels, right=False)
result["classification"] = []
for label in labels:
    result["classification"].append([
        label,
        int((dep_status == label).sum()), round(float((dep_status == label).mean() * 100), 2),
        int((arr_status == label).sum()), round(float((arr_status == label).mean() * 100), 2),
    ])

# IQR
q1 = float(df["ArrDelay"].quantile(0.25))
q3 = float(df["ArrDelay"].quantile(0.75))
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
below = int((df["ArrDelay"] < lower).sum())
above = int((df["ArrDelay"] > upper).sum())
result["iqr"] = {
    "q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper,
    "below": below, "above": above, "total": below + above,
    "share": round((below + above) / len(df) * 100, 2),
    "min": float(df["ArrDelay"].min()), "max": float(df["ArrDelay"].max()),
}

# Delay change
df["DelayChange"] = df["ArrDelay"] - df["DepDelay"]
change = df["DelayChange"]
result["delay_change"] = {
    "mean": round(float(change.mean()), 2),
    "median": round(float(change.median()), 2),
    "std": round(float(change.std()), 2),
    "min": float(change.min()),
    "max": float(change.max()),
    "p01": float(change.quantile(0.01)),
    "p05": float(change.quantile(0.05)),
    "p25": float(change.quantile(0.25)),
    "p75": float(change.quantile(0.75)),
    "p95": float(change.quantile(0.95)),
    "p99": float(change.quantile(0.99)),
    "decreased": int((change < 0).sum()),
    "decreased_pct": round(float((change < 0).mean() * 100), 2),
    "unchanged": int((change == 0).sum()),
    "unchanged_pct": round(float((change == 0).mean() * 100), 2),
    "increased": int((change > 0).sum()),
    "increased_pct": round(float((change > 0).mean() * 100), 2),
}

corr_pearson = float(df[["DepDelay", "ArrDelay"]].corr(method="pearson").iloc[0, 1])
corr_spearman = float(df[["DepDelay", "ArrDelay"]].corr(method="spearman").iloc[0, 1])
result["correlation"] = {"pearson": round(corr_pearson, 3), "spearman": round(corr_spearman, 3)}

# Compensation
dep_delayed = df.loc[df["DepDelay"] >= 15].copy()
dep_delayed["RecoveredMinutes"] = dep_delayed["DepDelay"] - dep_delayed["ArrDelay"]
result["recovery"] = {
    "count": int(len(dep_delayed)),
    "decreased_pct": round(float((dep_delayed["RecoveredMinutes"] > 0).mean() * 100), 2),
    "unchanged_pct": round(float((dep_delayed["RecoveredMinutes"] == 0).mean() * 100), 2),
    "increased_pct": round(float((dep_delayed["RecoveredMinutes"] < 0).mean() * 100), 2),
    "mean": round(float(dep_delayed["RecoveredMinutes"].mean()), 2),
    "median": round(float(dep_delayed["RecoveredMinutes"].median()), 2),
    "arrived_under_15_pct": round(float((dep_delayed["ArrDelay"] < 15).mean() * 100), 2),
}

recovery_bins = [15, 30, 60, 120, 180, np.inf]
recovery_labels = ["15-29", "30-59", "60-119", "120-179", "180 и более"]
dep_delayed["DepDelayBin"] = pd.cut(dep_delayed["DepDelay"], bins=recovery_bins,
                                    labels=recovery_labels, right=False)
recovery_by_bin = dep_delayed.groupby("DepDelayBin", observed=True).agg(
    n=("DepDelay", "size"),
    mean_recovered=("RecoveredMinutes", "mean"),
    median_recovered=("RecoveredMinutes", "median"),
    share_recovered=("RecoveredMinutes", lambda s: (s > 0).mean() * 100),
    under_15=("ArrDelay", lambda s: (s < 15).mean() * 100),
)
result["recovery_by_bin"] = [
    [str(idx), int(row.n), round(float(row.mean_recovered), 2),
     round(float(row.median_recovered), 2), round(float(row.share_recovered), 2),
     round(float(row.under_15), 2)]
    for idx, row in recovery_by_bin.iterrows()
]

# Monthly variant
monthly = df.groupby("Month").agg(
    n=("ArrDelay", "size"),
    dep_mean=("DepDelay", "mean"),
    dep_median=("DepDelay", "median"),
    arr_mean=("ArrDelay", "mean"),
    arr_median=("ArrDelay", "median"),
    p90=("ArrDelay", lambda s: s.quantile(0.90)),
    ge15=("ArrDelay", lambda s: (s >= 15).mean() * 100),
    ge60=("ArrDelay", lambda s: (s >= 60).mean() * 100),
).reset_index()
result["monthly"] = [
    [int(row.Month), int(row.n), round(float(row.dep_mean), 2), round(float(row.dep_median), 2),
     round(float(row.arr_mean), 2), round(float(row.arr_median), 2), round(float(row.p90), 1),
     round(float(row.ge15), 2), round(float(row.ge60), 2)]
    for row in monthly.itertuples()
]
monthly.round(2).to_csv(TABLES / "work_04_monthly.csv", index=False, encoding="utf-8-sig")

max_mean_month = int(monthly.loc[monthly["arr_mean"].idxmax(), "Month"])
max_median_month = int(monthly.loc[monthly["arr_median"].idxmax(), "Month"])
max_p90_month = int(monthly.loc[monthly["p90"].idxmax(), "Month"])
min_mean_month = int(monthly.loc[monthly["arr_mean"].idxmin(), "Month"])
result["monthly_leaders"] = {
    "max_mean_month": max_mean_month,
    "max_median_month": max_median_month,
    "max_p90_month": max_p90_month,
    "min_mean_month": min_mean_month,
    "min_mean_value": round(float(monthly["arr_mean"].min()), 2),
    "max_mean_value": round(float(monthly["arr_mean"].max()), 2),
    "n_min": int(monthly["n"].min()),
    "n_max": int(monthly["n"].max()),
}

# Extremes
extreme_cols = ["FlightDate", "UniqueCarrier", "FlightNum", "TailNum", "Origin", "Dest",
                "DepDelay", "ArrDelay", "ActualElapsedTime", "CRSElapsedTime",
                "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
df["DelayChange"] = df["ArrDelay"] - df["DepDelay"]
top = df.sort_values("ArrDelay", ascending=False).head(10)
result["extremes"] = []
for row in top.itertuples():
    reasons = [getattr(row, c) for c in ["CarrierDelay", "WeatherDelay", "NASDelay",
                                         "SecurityDelay", "LateAircraftDelay"]]
    reason_sum = None if all(pd.isna(x) for x in reasons) else round(float(np.nansum(reasons)), 1)
    result["extremes"].append([
        row.FlightDate.strftime("%d.%m.%Y"), str(row.UniqueCarrier), int(row.FlightNum),
        str(row.Origin), str(row.Dest), round(float(row.DepDelay), 1),
        round(float(row.ArrDelay), 1), round(float(row.DelayChange), 1),
        float(row.ActualElapsedTime), float(row.CRSElapsedTime), reason_sum,
    ])

earliest = df.sort_values("ArrDelay", ascending=True).head(10)
result["earliest"] = [
    [row.FlightDate.strftime("%d.%m.%Y"), str(row.UniqueCarrier), int(row.FlightNum),
     str(row.Origin), str(row.Dest), round(float(row.DepDelay), 1),
     round(float(row.ArrDelay), 1), round(float(row.ArrDelay - row.DepDelay), 1)]
    for row in earliest.itertuples()
]

# Figures
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df["DepDelay"], bins=120, color="#3b6ea5", edgecolor="white")
ax.axvline(df["DepDelay"].mean(), color="#c0392b", linestyle="--", linewidth=1.5,
           label=f"Среднее {df['DepDelay'].mean():.1f} мин")
ax.axvline(df["DepDelay"].median(), color="#e67e22", linestyle="-.", linewidth=1.5,
           label=f"Медиана {df['DepDelay'].median():.0f} мин")
ax.set_xlabel("Задержка отправления, мин")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Гистограмма задержки отправления (полный диапазон)")
ax.legend()
fig.savefig(FIGURES / "fig_04_hist_dep.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df["DepDelay"].clip(upper=240), bins=80, color="#3b6ea5", edgecolor="white")
ax.set_xlabel("Задержка отправления, мин (значения >240 объединены)")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Задержка отправления: центральная часть распределения")
fig.savefig(FIGURES / "fig_04_hist_dep_zoom.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df["ArrDelay"], bins=120, color="#b5651d", edgecolor="white")
ax.axvline(df["ArrDelay"].mean(), color="#c0392b", linestyle="--", linewidth=1.5,
           label=f"Среднее {df['ArrDelay'].mean():.1f} мин")
ax.axvline(df["ArrDelay"].median(), color="#e67e22", linestyle="-.", linewidth=1.5,
           label=f"Медиана {df['ArrDelay'].median():.0f} мин")
ax.set_xlabel("Задержка прибытия, мин")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Гистограмма задержки прибытия (полный диапазон)")
ax.legend()
fig.savefig(FIGURES / "fig_04_hist_arr.png")
plt.close(fig)

low = min(df["DepDelay"].quantile(0.01), df["ArrDelay"].quantile(0.01))
high = max(df["DepDelay"].quantile(0.99), df["ArrDelay"].quantile(0.99))
sample = df.loc[
    df["DepDelay"].between(low, high) & df["ArrDelay"].between(low, high)
]
fig, ax = plt.subplots(figsize=(10, 5))
bins_range = np.linspace(low, high, 81)
ax.hist(sample["DepDelay"], bins=bins_range, alpha=0.55, label="Задержка отправления", color="#3b6ea5")
ax.hist(sample["ArrDelay"], bins=bins_range, alpha=0.55, label="Задержка прибытия", color="#e67e22")
ax.set_xlabel("Задержка, мин")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Сравнение распределений задержек (диапазон 1-99 %)")
ax.legend()
fig.savefig(FIGURES / "fig_04_compare.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
bp = ax.boxplot(
    [df["DepDelay"].dropna(), df["ArrDelay"].dropna()],
    tick_labels=["Отправление", "Прибытие"], showfliers=False, patch_artist=True,
)
for patch, color in zip(bp["boxes"], ["#3b6ea5", "#e67e22"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.set_xlabel("Показатель")
ax.set_ylabel("Задержка, мин")
ax.set_title("Диаграммы размаха задержек (без отдельных выбросов)")
fig.savefig(FIGURES / "fig_04_box.png")
plt.close(fig)

change_low, change_high = change.quantile(0.01), change.quantile(0.99)
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(change.clip(change_low, change_high), bins=80, color="#6a4c93", edgecolor="white")
ax.axvline(0, color="black", linestyle="--", linewidth=1.5)
ax.set_xlabel("Изменение задержки (ArrDelay - DepDelay), мин")
ax.set_ylabel("Число рейсов, ед.")
ax.set_title("Изменение задержки между отправлением и прибытием (диапазон 1-99 %)")
fig.savefig(FIGURES / "fig_04_delay_change.png")
plt.close(fig)

plot_sample = df.sample(n=min(50000, len(df)), random_state=42)
plot_min = min(plot_sample["DepDelay"].quantile(0.01), plot_sample["ArrDelay"].quantile(0.01))
plot_max = max(plot_sample["DepDelay"].quantile(0.99), plot_sample["ArrDelay"].quantile(0.99))
fig, ax = plt.subplots(figsize=(8, 6.5))
hb = ax.hexbin(
    plot_sample["DepDelay"].clip(plot_min, plot_max),
    plot_sample["ArrDelay"].clip(plot_min, plot_max),
    gridsize=55, bins="log", cmap="viridis", mincnt=1,
)
ax.plot([plot_min, plot_max], [plot_min, plot_max], color="#c0392b",
        linestyle="--", linewidth=1.5, label="ArrDelay = DepDelay")
ax.set_xlim(plot_min, plot_max)
ax.set_ylim(plot_min, plot_max)
ax.set_xlabel("Задержка отправления, мин")
ax.set_ylabel("Задержка прибытия, мин")
ax.set_title("Связь задержек отправления и прибытия (диапазон 1-99 %, 50 000 рейсов)")
fig.colorbar(hb, ax=ax, label="Число рейсов (log)")
ax.legend()
fig.savefig(FIGURES / "fig_04_scatter.png")
plt.close(fig)

sorted_arr = np.sort(df["ArrDelay"].dropna().to_numpy())
cumulative = np.arange(1, len(sorted_arr) + 1) / len(sorted_arr)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(sorted_arr, cumulative, color="#b5651d")
ax.axvline(15, color="#c0392b", linestyle="--", label="15 мин")
ax.axhline(0.90, color="gray", linestyle=":", label="90% рейсов")
ax.set_xlim(df["ArrDelay"].quantile(0.01), df["ArrDelay"].quantile(0.99))
ax.set_xlabel("Задержка прибытия, мин")
ax.set_ylabel("Доля рейсов (0-1)")
ax.set_title("Эмпирическая функция распределения задержки прибытия (диапазон 1-99 %)")
ax.legend()
fig.savefig(FIGURES / "fig_04_ecdf.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(monthly["Month"], monthly["arr_mean"], marker="o", label="Средняя задержка прибытия")
ax.plot(monthly["Month"], monthly["arr_median"], marker="s", label="Медианная задержка прибытия")
ax.plot(monthly["Month"], monthly["dep_mean"], marker="^", linestyle="--", alpha=0.7,
        label="Средняя задержка отправления")
ax.set_xticks(range(1, 13))
ax.set_xlabel("Месяц")
ax.set_ylabel("Задержка, мин")
ax.set_title("Средняя и медианная задержка по месяцам")
ax.legend()
fig.savefig(FIGURES / "fig_04_monthly_mean_median.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(monthly["Month"], monthly["ge15"], color="#3b6ea5")
ax.set_xticks(range(1, 13))
ax.set_xlabel("Месяц")
ax.set_ylabel("Доля рейсов с ArrDelay >= 15, %")
ax.set_title("Доля рейсов с задержкой прибытия 15 минут и более по месяцам")
for x, y in zip(monthly["Month"], monthly["ge15"]):
    ax.text(x, y + 0.4, f"{y:.1f}", ha="center", fontsize=8)
ax.set_ylim(0, monthly["ge15"].max() * 1.15)
fig.savefig(FIGURES / "fig_04_monthly_share15.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 5))
month_boxes = [df.loc[df["Month"] == m, "ArrDelay"].dropna() for m in range(1, 13)]
bp = ax.boxplot(month_boxes, tick_labels=[str(m) for m in range(1, 13)],
                showfliers=False, patch_artist=True)
for patch in bp["boxes"]:
    patch.set_facecolor("#3b6ea5")
    patch.set_alpha(0.55)
ax.set_xlabel("Месяц")
ax.set_ylabel("Задержка прибытия, мин")
ax.set_title("Распределение задержки прибытия по месяцам (без выбросов; y-ось ограничена 200 мин)")
ax.set_ylim(0, 200)
fig.savefig(FIGURES / "fig_04_monthly_box.png")
plt.close(fig)

save_json(result, REPORTS / "work_04.json")
print("work 04 done", len(df))
print("mean/median arr", df["ArrDelay"].mean(), df["ArrDelay"].median())
print("monthly max", result["monthly_leaders"])
print("iqr", result["iqr"])
print("recovery", result["recovery"])
