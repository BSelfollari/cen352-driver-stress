"""Compare models with repeated 5-fold CV, make plots, save model + submission."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, KFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, PolynomialFeatures
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ExperienceScaledLinear, NUM_COLS, RAW_COLS, EXP_MAP

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
X, y = train[RAW_COLS], train["stress_index"]

def prep():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("exp", OrdinalEncoder(categories=[["Beginner", "Intermediate", "Expert"]]), ["driver_experience_level"]),
        ("wea", OneHotEncoder(), ["weather_condition"]),
    ])

models = {
    "Mean baseline": DummyRegressor(),
    "Ridge (linear)": make_pipeline(prep(), RidgeCV(alphas=[0.1, 1, 10])),
    "Ridge + poly deg 2": make_pipeline(prep(), PolynomialFeatures(2), StandardScaler(), RidgeCV(alphas=[1, 10, 100])),
    "Random Forest": make_pipeline(prep(), RandomForestRegressor(300, min_samples_leaf=20, n_jobs=-1, random_state=0)),
    "LightGBM": make_pipeline(prep(), lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, verbose=-1, random_state=0)),
    "MLP (64-32)": make_pipeline(prep(), MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, random_state=0)),
    "Experience-scaled linear (10 numbers, final)": ExperienceScaledLinear(),
    "Experience-scaled linear, symmetric (8 numbers)": ExperienceScaledLinear(symmetric=True),
}

rkf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
rows = []
for name, m in models.items():
    scores = []
    for tr_i, va_i in rkf.split(X):
        mm = clone(m).fit(X.iloc[tr_i], y.iloc[tr_i])
        scores.append(np.sqrt(np.mean((mm.predict(X.iloc[va_i]) - y.iloc[va_i]) ** 2)))
    rows.append({"model": name, "cv_rmse_mean": np.mean(scores), "cv_rmse_std": np.std(scores)})
    print(f"{name:34s} {np.mean(scores):.4f} +/- {np.std(scores):.4f}", flush=True)
res = pd.DataFrame(rows).sort_values("cv_rmse_mean")
res.to_csv(ROOT / "results/cv_results.csv", index=False)

# final model
final = ExperienceScaledLinear().fit(X, y)
joblib.dump(final, ROOT / "models/model.joblib")
json.dump({k: float(v) for k, v in final.describe().items()}, open(ROOT / "results/parameters.json", "w"), indent=2)
sub = pd.DataFrame({"id": test["id"], "stress_index": final.predict(test[RAW_COLS]).round(4)})
sub.to_csv(ROOT / "results/submission.csv", index=False)
print("submission", sub.shape, sub.stress_index.describe().round(2).to_dict())

# plots (out-of-fold)
oof = cross_val_predict(ExperienceScaledLinear(), X, y, cv=KFold(5, shuffle=True, random_state=0))
resid = y - oof
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].scatter(oof, y, s=2, alpha=.25); ax[0].plot([0, 100], [0, 100], "r"); ax[0].set(xlabel="Predicted (out-of-fold)", ylabel="Actual", title="Predicted vs actual")
ax[1].scatter(oof, resid, s=2, alpha=.25); ax[1].axhline(0, c="r"); ax[1].set(xlabel="Predicted", ylabel="Residual", title="Residuals vs predicted")
ax[2].hist(resid, bins=60); ax[2].set(xlabel="Residual", title=f"Residual distribution (std={resid.std():.2f})")
plt.tight_layout(); plt.savefig(ROOT / "results/diagnostics.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
r = res.sort_values("cv_rmse_mean", ascending=False)
ax.barh(r["model"], r["cv_rmse_mean"], xerr=r["cv_rmse_std"]); ax.set(xlabel="CV RMSE (lower is better)", title="Model comparison")
plt.tight_layout(); plt.savefig(ROOT / "results/model_comparison.png", dpi=130); plt.close()

# training-size learning curve for the LightGBM vs ours
sizes = [500, 1000, 2000, 5000, 10000, 20000, 28000]
va = np.arange(28000, 35000)
lc = {k: [] for k in ["LightGBM", "Experience-scaled linear, symmetric (8 numbers)"]}
for n in sizes:
    for k in lc:
        mm = clone(models[k]).fit(X.iloc[:n], y.iloc[:n])
        lc[k].append(np.sqrt(np.mean((mm.predict(X.iloc[va]) - y.iloc[va]) ** 2)))
fig, ax = plt.subplots(figsize=(6, 4))
for k, v in lc.items(): ax.plot(sizes, v, marker="o", label=k)
ax.set(xscale="log", xlabel="Training rows", ylabel="Validation RMSE", title="Learning curve"); ax.legend()
plt.tight_layout(); plt.savefig(ROOT / "results/learning_curve.png", dpi=130); plt.close()
print(json.dumps(pd.DataFrame(lc, index=sizes).round(3).to_dict(), indent=1))
