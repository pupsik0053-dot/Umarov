from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "flights_2008.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = ROOT / "figures"

for folder in (DATA_PROCESSED, REPORTS, TABLES, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)


def load_raw():
    df = pd.read_csv(DATA_RAW, low_memory=False)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


def validate_hhmm(series):
    values = pd.to_numeric(series, errors="coerce")
    is_integer = values.isna() | np.isclose(values, np.round(values))
    integer_values = values.round()
    hours = integer_values // 100
    minutes = integer_values % 100
    standard_time = hours.between(0, 23) & minutes.between(0, 59)
    midnight_2400 = (hours == 24) & (minutes == 0)
    return values.isna() | (is_integer & (standard_time | midnight_2400))


def hhmm_to_minutes(series):
    values = pd.to_numeric(series, errors="coerce")
    integer_values = values.round()
    hours = integer_values // 100
    minutes = integer_values % 100
    valid_standard = hours.between(0, 23) & minutes.between(0, 59)
    valid_2400 = (hours == 24) & (minutes == 0)
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result.loc[valid_standard] = (
        hours.loc[valid_standard] * 60 + minutes.loc[valid_standard]
    )
    result.loc[valid_2400] = 0
    return result


def hhmm_day_shift(series):
    values = pd.to_numeric(series, errors="coerce")
    return (values == 2400).astype("int8")


def add_dep_delay(df):
    if "DepDelay" in df.columns:
        df["DepDelay"] = pd.to_numeric(df["DepDelay"], errors="coerce")
        df["DepDelaySource"] = np.where(df["DepDelay"].notna(), "source", "missing")
        return df

    dep_minutes = hhmm_to_minutes(df["DepTime"])
    crs_minutes = hhmm_to_minutes(df["CRSDepTime"])
    delta = dep_minutes - crs_minutes
    delta = np.where(delta < -720, delta + 1440, delta)
    delta = np.where(delta > 720, delta - 1440, delta)
    delta = pd.Series(delta, index=df.index)

    reconstructed = (
        df["ArrDelay"]
        - (df["ActualElapsedTime"] - df["CRSElapsedTime"])
    )
    ambiguous = (delta - reconstructed).abs() > 100
    delta.loc[ambiguous] = reconstructed.loc[ambiguous]
    df["DepDelay"] = delta.astype("float64")
    df["DepDelaySource"] = np.where(ambiguous, "reconstructed", "hhmm")
    return df


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NA:
        return None
    raise TypeError(f"Object of type {type(value)} is not JSON serializable")


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, default=json_default)


def round_list(series, digits=2):
    return [None if pd.isna(x) else round(float(x), digits) for x in series]
