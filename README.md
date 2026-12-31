# 🐄 Early detection of dairy cows with abnormal milk drops

A decision-support tool that flags cows whose daily milk yield falls unusually, so they can be
checked early by the farmer or vet. Built end to end in Python: data cleaning, exploratory analysis,
feature engineering, simulated test labels, rule baselines, a LightGBM model, and a Streamlit dashboard.

**Live demo:** https://dairy-milk-drop-alerts.streamlit.app

!C:\Users\USER\OneDrive\Documents\Detecting Low milk yield in Dairy cows\dashboard.png

## The problem
A drop in milk yield is often one of the first visible signs of illness (mastitis, lameness,
metabolic problems). Catching it a few days earlier can mean faster treatment and less lost milk.
The challenge: milk varies naturally from day to day, so alerts must be sensitive **without**
flooding the farmer with false alarms.

## Data
Rothamsted Research, North Wyke Farm Platform: *GrazeMore – milk yield data*
(Chamberlain, Mead, Rivero & Wilkinson, 2022), https://doi.org/10.23637/rothamsted.988xw,
licensed under CC BY 4.0. Six grazing trials (2019–2021), 753 cows, 13,994 cow-days.

The data has no illness records, so for testing I **injected simulated drops** into 150 healthy
cows (75 sudden: 25–40% within 2 days; 75 gradual: 15–25% over 7 days) and kept the other cows as controls.

## Approach (notebooks)
| Notebook | What it does |
|---|---|
| 01 | Load and clean the six trial files into one tidy table |
| 02 | Exploratory analysis: lactation curves, herd effects, impossible readings, missed milkings |
| 03 | Feature engineering with no data leakage (only past information) |
| 04 | Create test labels by injecting simulated drops |
| 05 | Rule-based baselines, scored at a fixed false-alarm budget |
| 06 | LightGBM expected-yield model, tested leave-one-trial-out |
| 07 | Package the chosen rule into `src/` and build the dashboard |

## Results (budget: about 3 false alarms per 100 healthy cow-days)
| Alert method | False alarms /100 | Sudden cows caught | Gradual cows caught | Precision |
|---|---|---|---|---|
| **Rule: 25% below own 7-day normal OR 3 kg slide vs herd (chosen)** | 2.6 | 98.7% | **61.3%** | **67.9%** |
| 20% below own 7-day normal | 2.8 | 100% | 49.3% | 51.4% |
| 3-day gap vs expected (normal + herd change) | 2.8 | 100% | 45.3% | 55.7% |
| LightGBM expected-yield gap | 2.8 | 100% | 26.7% | 40.6% |

Median time to first alert: 1 day (sudden), 4.5 days (gradual).

## Key findings
- **A simple, explainable rule won.** Flagging a cow when she is 25% below her own 7-day normal *or* has lost 3 kg against the herd compared with a week earlier caught 98.7% of sudden and 61.3% of gradual drops, with 2.6 false alarms per 100 healthy cow-days. That is the best of every method tested at the same false-alarm budget.
- **The machine-learning model predicted normal milk well, but did not detect drops better.** A LightGBM expected-yield model, tested on trials it had never seen (leave-one-trial-out), had a slightly lower error than a simple formula in 5 of 6 trials (about 1-4%), yet caught only 26.7% of gradual drops at the same false-alarm rate.
- **Why 1: the baseline absorbs slow slides.** Expected milk built on the last 7 days slides down together with a declining cow, so a gradual drop never looks large. The winning rule's slide part compares her with an older, week-earlier baseline instead.
- **Why 2: the test design fooled the herd adjustment.** Up to 31% of a herd was in a simulated drop at the same time. This pulled the herd average down and partly "excused" each drop. Rebuilding the herd average from healthy cows only raised gradual detection from 26.7% to 41.3%, still below the rule.
- **Overfitting was visible.** With default settings the model's error was 0.81 kg on training data but 1.99 kg on an unseen trial. Smaller, regularised trees and a better target (the change from the cow's own normal) narrowed the gap and improved the test error to 1.91 kg.
- **Lesson learned:** judge every method on the real goal (cows caught at a fixed false-alarm budget), not on a stand-in such as prediction error, which can improve for the wrong reasons.

## Limitations
- Drops are **simulated**; real illness can look different (e.g. missed milkings, which were not simulated).
- All trials come from **one research farm**; performance on other farms is unknown.
- About 1 in 4 cows was in a drop at the same time, far more than on a real farm.
- Some "false alarms" are real problems the labels don't know about (e.g. cow 742 in Trial 14),
  so precision is probably underestimated.

## Run it yourself

~~~
pip install -r requirements.txt
streamlit run app.py
~~~

Upload a CSV or Excel file with columns `cow, date, yield_am, yield_pm` (optional: `parity, dim`),
or use the built-in demo farm. To re-run the notebooks you also need `scikit-learn` and `lightgbm`.

## Project structure

~~~
app.py              Streamlit dashboard
src/                prepare.py, features.py, alerts.py, pipeline.py
data/raw/           the six GrazeMore Excel files
data/sample/        demo farm file used by the app
results/            result tables from notebooks 05-06
01_…07_….ipynb      the analysis, step by step
~~~

## Next steps
- **Shadow pilot on a real farm:** run the alerts alongside the normal routine for 2-3 months, record what the farmer or vet finds for every alert, and measure real precision and recall.
- **Re-tune the alert lines on real cases** once confirmed illnesses are available, and revisit the ML model with a week-older ("slide-aware") baseline.
- **Add missed-milking and herd-wide alerts**, e.g. flag days like 17 May 2021, when 55 cows missed a milking, as a machine or herd problem rather than 55 separate cow problems.
- **Test on other farms, breeds and housing systems**, and import data automatically from the milking system.
- **Add automated tests** (pytest) for the data preparation and alert code.

## Author
**David Kamiti**: Data Scientist with a passion for agriculture and animals health"
https://www.linkedin.com/feed/

This project is for learning and portfolio purposes and is not veterinary advice.
