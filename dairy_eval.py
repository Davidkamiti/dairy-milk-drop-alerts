import pandas as pd


def evaluate(df, flag_col):
    """Score an alert rule (a True/False column) against the injected drop labels."""
    flag = df[flag_col].fillna(False).astype(bool)
    drop = df["is_drop"]
    sudden = df["drop_type"] == "sudden"
    gradual = df["drop_type"] == "gradual"
    control = ~df["drop_cow"]

    r = {}
    # Day level
    r["sudden days caught %"] = flag[drop & sudden].mean() * 100
    r["gradual days caught %"] = flag[drop & gradual].mean() * 100
    r["false alarms per 100 control cow-days"] = flag[control].mean() * 100
    r["precision %"] = (flag & drop).sum() / flag.sum() * 100

    # Cow level: was each host cow flagged at least once during her drop, and how early?
    first_alert = df[flag & drop].groupby("cow_uid")["drop_day"].min()
    host_type = df[df["drop_cow"]].groupby("cow_uid")["drop_type"].first()
    caught = host_type.index.isin(first_alert.index)
    r["sudden cows caught %"] = caught[host_type == "sudden"].mean() * 100
    r["gradual cows caught %"] = caught[host_type == "gradual"].mean() * 100

    days = first_alert.reindex(host_type.index)
    r["median days to first alert (sudden)"] = days[host_type == "sudden"].median()
    r["median days to first alert (gradual)"] = days[host_type == "gradual"].median()

    return pd.Series(r).round(1)
