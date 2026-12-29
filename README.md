# CEN 352 – Predicting Driver Stress in a Smart City

Epoka University · Department of Computer Engineering · 2026–2027 · Team **Santa’s Helpers**

| | Link |
|---|---|
| Live Streamlit app | https://cen352-driver-stress-s5hyvwztfemor6xgeuyxk6.streamlit.app/ |
| Final Kaggle notebook (public) | _paste the public notebook URL here_ |
| Kaggle competition | _paste the competition link here_ |

## Task
Predict a driver’s `stress_index` (0–100) from traffic density, horn events, average speed, signal wait time,
road quality, weather and driver experience. It is a regression problem scored with RMSE.

## What we found
Fitting a separate linear model per experience level showed that every coefficient, including the intercept,
scales by about the same factor. Experience acts as a multiplier on one shared linear stress score:

`stress = m[experience] × (b0 + b · x) + c[experience]`, with m ≈ 1.20 (Beginner), 1 (Intermediate), 0.81 (Expert)
and offsets c ≈ −1.0, 0, +0.9. The model has 10 numbers, is fitted by least squares in a custom scikit-learn
estimator, and reaches a cross-validated RMSE of about 4.859, which is close to the noise of the data (about 4.858).
Weather has no effect. An 8-number symmetric variant (multipliers 1±d, offsets ∓o) is 0.0004 better in cross-validation.

| Model | CV RMSE (5-fold × 2) |
|---|---|
| Our model, 10 numbers (final) | 4.859 |
| MLP (64-32) | 4.889 |
| LightGBM | 4.916 |
| Random forest | 4.964 |
| Ridge | 5.237 |
| Mean baseline | 16.348 |

Public leaderboard: 4.86318 (10 numbers) and 4.86338 (8 numbers).

## Repository layout
```
app.py                      Streamlit app
requirements.txt            packages for the app
src/model.py                ExperienceScaledLinear (custom scikit-learn model)
src/train.py                cross-validation comparison, plots, final fit, submission
notebooks/                  the two Kaggle notebooks (10 numbers, 8 numbers)
results/                    parameters, CV table, plots, submission files
models/model.joblib         fitted model (the app uses results/parameters.json)
report/                     final project report (PDF or Word)
presentation/               final slides and the speaking script
data/                       put train.csv and test.csv here (not committed)
```

## Setup and reproduction
```bash
pip install -r requirements.txt                  # app only
pip install lightgbm matplotlib joblib           # extra packages for src/train.py
# download train.csv and test.csv from the competition Data tab into data/
python src/train.py                              # reproduces the CV table, plots and submission files
streamlit run app.py                             # local app
```
The notebooks in `notebooks/` run on Kaggle with the competition data attached (use Save & Run All).

## Deploy on Streamlit Community Cloud
1. Push the repository to GitHub (it can be private first and made public after the deadlines).
2. Go to share.streamlit.io, sign in with GitHub, choose **New app**, select the repository and set `app.py` as the main file.
3. Open the app, test the sliders and both dropdowns, and put the URL in this README and in the report.

## Team roles
| Member | Role |
|---|---|
| _Name 1_ | _e.g. EDA, modelling, Kaggle submissions_ |
| _Name 2_ | _e.g. Streamlit app, GitHub, report, presentation_ |

## Notes
The data is synthetic and was adapted from the Smart City Traffic Stress Index Dataset by Sonal Shinde (CC0).
Only the files on the competition Data tab were used. Ethics, privacy and bias are discussed in the report.
