"""Dairy milk-drop alerts: upload daily milk records, see which cows to check."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.alerts import SLIDE_KG, SUDDEN_PCT, alert_list
from src.pipeline import analyse

DEMO_FILE = Path(__file__).parent / "data" / "sample" / "farm_example.csv"

st.set_page_config(page_title="Dairy milk-drop alerts", page_icon="🐄", layout="wide")
st.title("🐄 Dairy milk-drop alerts")
st.write(
    "Upload daily milk records to see which cows gave noticeably less milk than usual, "
    "so they can be checked early. This is a decision-support tool, not a diagnosis."
)

# ---- 1. Choose the data (sidebar) ----
st.sidebar.header("1. Your data")
uploaded = st.sidebar.file_uploader("Milk records (CSV or Excel)", type=["csv", "xlsx"])
herd_name = st.sidebar.text_input("Herd name", value="my_farm")
dayfirst = st.sidebar.checkbox("Dates are day/month/year", value=True)
st.sidebar.caption("Required columns: cow, date, yield_am, yield_pm. Optional: parity, dim.")

if uploaded is not None:
    if uploaded.name.lower().endswith(".xlsx"):
        raw = pd.read_excel(uploaded)
    else:
        raw = pd.read_csv(uploaded)
    source = uploaded.name
else:
    raw = pd.read_csv(DEMO_FILE)
    herd_name = "demo_farm"
    source = "demo farm (GrazeMore Trial 14 with test drops)"
st.sidebar.success(f"Showing: {source}")

try:
    table, report = analyse(raw, herd_name=herd_name, dayfirst=dayfirst)
except ValueError as err:
    st.error(f"Could not read this file: {err}")
    st.stop()

# ---- 2. Data check ----
st.header("2. Data check")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cows", report["cows"])
c2.metric("Last day in file", report["last_date"])
c3.metric("Missed milkings", report["missed_milkings"])
c4.metric("Impossible readings removed", report["impossible_readings"])
st.caption(f'Period: {report["first_date"]} to {report["last_date"]}')
if report["duplicates_removed"] or report["bad_dates_removed"]:
    st.warning(f'Removed {report["duplicates_removed"]} duplicate rows and '
               f'{report["bad_dates_removed"]} rows with unreadable dates.')

# ---- 3. Cows to check ----
st.header("3. Cows to check")
days = sorted(table["date"].dt.date.unique(), reverse=True)
day = st.selectbox("Day", days, format_func=lambda d: d.strftime("%a %d %b %Y"))
to_check = alert_list(table, pd.Timestamp(day))
st.metric("Cows to check", len(to_check))

if to_check.empty:
    st.success("No cows flagged on this day.")
else:
    shown = to_check.copy()
    shown["today_kg"] = shown["today_kg"].map(lambda x: "no reading" if pd.isna(x) else f"{x:.1f}")
    st.dataframe(shown, hide_index=True)
    st.download_button("Download this list (CSV)", to_check.to_csv(index=False),
                       file_name=f"cows_to_check_{day}.csv", mime="text/csv")

st.caption(
    f"Sudden drop: {abs(SUDDEN_PCT):.0f}% or more below her 7-day normal. "
    f"Slow slide: lost {abs(SLIDE_KG):.0f} kg or more against the herd compared with a week earlier. "
    "Severity 1.0 = on the alert line, 2.0 = twice as far."
)

# ---- 4. Look at one cow ----
st.header("4. Look at one cow")
cow_options = list(to_check["cow"]) if not to_check.empty else sorted(table["cow"].unique())
cow = st.selectbox("Cow", cow_options)
one = table[table["cow"] == cow]

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(one["date"], one["yield_total"], marker="o", label="Daily milk (kg)")
ax.plot(one["date"], one["roll7"], linestyle="--", label="Her 7-day normal")
ax.plot(one["date"], one["herd_avg"], color="grey", alpha=0.6, label="Herd average")
flagged = one[one["alert"]]
ax.scatter(flagged["date"], flagged["yield_total"], color="red", s=60, zorder=3, label="Alert day")
ax.axvline(pd.Timestamp(day), color="black", linewidth=0.8)
ax.set_ylabel("kg per day")
ax.legend()
fig.autofmt_xdate()
st.pyplot(fig)

st.caption("Alert rule tested on the Rothamsted GrazeMore data (CC BY 4.0) with simulated milk drops. "
           "Always confirm with your own observation or your vet.")
