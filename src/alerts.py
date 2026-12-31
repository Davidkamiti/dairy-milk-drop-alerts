"""The champion alert rule from Notebook 05, with plain-language reasons."""
import numpy as np
import pandas as pd

SUDDEN_PCT = -25.0   # alert if today is 25% or more below her own 7-day normal
SLIDE_KG = -3.0      # alert if she has lost 3 kg or more against the herd, last 3 days vs a week earlier


def add_alerts(df):
    """Add alert columns to a table that already has the make_features() columns."""
    df = df.sort_values(["cow_uid", "date"]).reset_index(drop=True).copy()
    df["alert_sudden"] = df["pct_vs_roll7"] <= SUDDEN_PCT
    df["alert_slide"] = df["herd_gap_slide"] <= SLIDE_KG
    df["alert"] = df["alert_sudden"] | df["alert_slide"]

    df["reason"] = ""
    df.loc[df["alert_slide"], "reason"] = "Slow slide vs herd"
    df.loc[df["alert_sudden"], "reason"] = "Sudden drop"
    df.loc[df["alert_sudden"] & df["alert_slide"], "reason"] = "Sudden drop + slow slide"

    df["normal_week_ago"] = df.groupby("cow_uid")["roll7"].shift(7)
    df["severity"] = np.fmax(df["pct_vs_roll7"] / SUDDEN_PCT, df["herd_gap_slide"] / SLIDE_KG)
    return df


def alert_list(df, date=None):
    """The cows to check on one day (default: the latest day), worst first."""
    if date is None:
        date = df["date"].max()
    day = df[(df["date"] == date) & df["alert"]]
    cols = ["cow", "yield_total", "roll7", "normal_week_ago", "pct_vs_roll7",
            "herd_gap_slide", "severity", "reason"]
    return (
        day[cols]
        .rename(columns={
            "yield_total": "today_kg",
            "roll7": "normal_kg",
            "normal_week_ago": "normal_week_ago_kg",
            "pct_vs_roll7": "pct_vs_normal",
            "herd_gap_slide": "kg_lost_vs_herd",
        })
        .sort_values("severity", ascending=False)
        .round(1)
        .reset_index(drop=True)
    )
