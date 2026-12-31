"""Turn a farm's daily milk file into the standard table the alert code needs."""
import numpy as np
import pandas as pd

REQUIRED = ["cow", "date", "yield_am", "yield_pm"]
OPTIONAL = ["parity", "dim"]
MAX_RATIO = 3.0   # a milking more than 3x the cow's usual is treated as a recording error


def prepare_farm_data(raw, herd_name="my_farm", dayfirst=True):
    """Clean a farm file (one row per cow per day). Returns (clean table, report)."""
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()

    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {missing_cols}. Needed: {REQUIRED}")

    report = {"rows_in_file": len(df)}

    df["date"] = pd.to_datetime(df["date"], dayfirst=dayfirst, errors="coerce").dt.normalize()
    report["bad_dates_removed"] = int(df["date"].isna().sum())
    df = df[df["date"].notna()].copy()

    for col in ["yield_am", "yield_pm"] + OPTIONAL:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df["cow"] = df["cow"].astype(str).str.strip()
    before = len(df)
    df = df.drop_duplicates(subset=["cow", "date"], keep="last")
    report["duplicates_removed"] = before - len(df)

    df["data_error"] = False
    for col in ["yield_am", "yield_pm"]:
        usual = df.groupby("cow")[col].transform("median")
        bad = (df[col] < 0) | (df[col] > MAX_RATIO * usual)
        df.loc[bad, col] = np.nan
        df["data_error"] = df["data_error"] | bad
    report["impossible_readings"] = int(df["data_error"].sum())

    df["yield_total"] = df["yield_am"] + df["yield_pm"]
    df["missed"] = df["yield_total"].isna() & ~df["data_error"]
    report["missed_milkings"] = int(df["missed"].sum())

    df["trial"] = herd_name
    df["cow_uid"] = herd_name + "_" + df["cow"]
    df = df.sort_values(["cow_uid", "date"]).reset_index(drop=True)

    report["cows"] = df["cow"].nunique()
    report["first_date"] = str(df["date"].min().date())
    report["last_date"] = str(df["date"].max().date())
    return df, report
