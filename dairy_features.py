import numpy as np

def make_features(df):
    """Build all model features from the EDA data (one row per cow per day)."""
    df = df.sort_values(["cow_uid", "date"]).reset_index(drop=True).copy()

    # Herd comparison (recalculated, because injected drops change the herd average)
    df["herd_avg"] = df.groupby(["trial", "date"])["yield_total"].transform("mean")
    df["diff_from_herd"] = df["yield_total"] - df["herd_avg"]

    # Her recent milk
    by_cow = df.groupby("cow_uid")["yield_total"]
    df["daily_change"] = by_cow.diff()
    df["lag1"] = by_cow.shift(1)
    df["lag2"] = by_cow.shift(2)
    df["roll3"] = by_cow.transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    df["roll7"] = by_cow.transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())

    # Today vs her own normal
    df["diff_vs_roll7"] = df["yield_total"] - df["roll7"]
    df["pct_vs_roll7"] = df["diff_vs_roll7"] / df["roll7"] * 100

    # Today vs her usual position in the herd (recent and older baselines)
    by_cow_herd = df.groupby("cow_uid")["diff_from_herd"]
    df["herd_gap_roll7"] = by_cow_herd.transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())
    df["herd_gap_change"] = df["diff_from_herd"] - df["herd_gap_roll7"]
    df["herd_gap_recent3"] = by_cow_herd.transform(lambda s: s.rolling(3, min_periods=2).mean())
    df["herd_gap_base"] = by_cow_herd.transform(lambda s: s.shift(7).rolling(7, min_periods=4).mean())
    df["herd_gap_slide"] = df["herd_gap_recent3"] - df["herd_gap_base"]

    # Missed milkings
    df["missed_last3"] = df.groupby("cow_uid")["missed"].transform(
        lambda s: s.astype(int).rolling(3, min_periods=1).sum()
    )
    df["herd_missed_rate"] = df.groupby(["trial", "date"])["missed"].transform("mean")
    df["solo_miss"] = df["missed"] & (df["herd_missed_rate"] < 0.10)

    # Who she is
    df["parity_group"] = df["parity"].clip(upper=6)
    df.loc[df["trial"] == "Trial_3_May19", "parity_group"] = np.nan
    df["am_share"] = df["yield_am"] / df["yield_total"]
    df.loc[df["trial"] == "Trial_14_May21", "am_share"] = np.nan

    return df


ID_COLS = ["trial", "cow_uid", "cow", "date", "trial_day", "treatment"]
TARGET_COLS = ["yield_total", "herd_avg", "data_error"]
FEATURE_COLS = [
    "lag1", "lag2", "roll3", "roll7",
    "daily_change", "diff_vs_roll7", "pct_vs_roll7",
    "diff_from_herd", "herd_gap_change", "herd_gap_slide",
    "missed", "missed_last3", "herd_missed_rate", "solo_miss",
    "dim", "parity_group", "am_share",
]
