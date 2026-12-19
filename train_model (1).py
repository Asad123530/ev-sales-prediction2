# Trains the models for the EV sales app and saves them in one file (ev_sales_model.pkl)
# Run:  python train_model.py   (train.csv must be in the same folder)
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

df = pd.read_csv("train.csv", encoding="utf-8-sig")
df["Month"] = pd.to_datetime(df["Date"]).dt.month

CAT = ["Region", "Brand", "Model", "Vehicle_Type", "Customer_Segment", "Fast_Charging_Option"]
NUM = ["Battery_Capacity_kWh", "Discount_Percentage", "Month"]
FEATURES = CAT + NUM
FEATURES_REV = FEATURES + ["Units_Sold"]


def prep(num_cols):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), num_cols),
    ])


def pipe(model, num_cols=NUM):
    return Pipeline([("prep", prep(num_cols)), ("model", model)])


# targets
median_units = float(df["Units_Sold"].median())
q33, q66 = [float(v) for v in df["Units_Sold"].quantile([1 / 3, 2 / 3])]
y_units = df["Units_Sold"]
y_logrev = np.log(df["Revenue"])
y_highlow = np.where(df["Units_Sold"] > median_units, "High", "Low")
y_perf = np.select([df["Units_Sold"] <= q33, df["Units_Sold"] <= q66], ["Poor", "Average"], "Excellent")

# the models we compare for every task
reg_units = {
    "Linear Regression": pipe(LinearRegression()),
    "KNN": pipe(KNeighborsRegressor(n_neighbors=20)),
    "Random Forest": pipe(RandomForestRegressor(200, min_samples_leaf=10, random_state=42)),
}
reg_revenue = {
    "Linear Regression": pipe(LinearRegression(), NUM + ["Units_Sold"]),
    "KNN": pipe(KNeighborsRegressor(n_neighbors=5, weights="distance"), NUM + ["Units_Sold"]),
    "Random Forest": pipe(RandomForestRegressor(200, min_samples_leaf=2, random_state=42), NUM + ["Units_Sold"]),
}


def clf_models():
    return {
        "Logistic Regression": pipe(LogisticRegression(C=0.1, max_iter=2000)),
        "KNN": pipe(KNeighborsClassifier(n_neighbors=25)),
        "Random Forest": pipe(RandomForestClassifier(200, min_samples_leaf=10, random_state=42)),
    }


models = {"units": reg_units, "revenue": reg_revenue, "highlow": clf_models(), "performance": clf_models()}

# cross-validation scores (every model is tested on records it did not train on)
kf = KFold(5, shuffle=True, random_state=42)
skf = StratifiedKFold(5, shuffle=True, random_state=42)
scores = {"units": {}, "revenue": {}, "highlow": {}, "performance": {}}

for name, m in reg_units.items():
    p = cross_val_predict(m, df[FEATURES], y_units, cv=kf)
    scores["units"][name] = {"R2": r2_score(y_units, p), "MAE": mean_absolute_error(y_units, p)}

for name, m in reg_revenue.items():
    p = np.exp(cross_val_predict(m, df[FEATURES_REV], y_logrev, cv=kf))
    scores["revenue"][name] = {"R2": r2_score(df["Revenue"], p), "MAE": mean_absolute_error(df["Revenue"], p)}

for task, y in [("highlow", y_highlow), ("performance", y_perf)]:
    for name, m in models[task].items():
        p = cross_val_predict(m, df[FEATURES], y, cv=skf)
        scores[task][name] = {"Accuracy": accuracy_score(y, p)}

baseline = {
    "units_MAE": mean_absolute_error(y_units, np.full(len(df), y_units.mean())),
    "revenue_MAE": mean_absolute_error(df["Revenue"], np.full(len(df), df["Revenue"].mean())),
    "highlow_accuracy": pd.Series(y_highlow).value_counts(normalize=True).max(),
    "performance_accuracy": pd.Series(y_perf).value_counts(normalize=True).max(),
}

# train every model on all the data
for name, m in reg_units.items():
    m.fit(df[FEATURES], y_units)
for name, m in reg_revenue.items():
    m.fit(df[FEATURES_REV], y_logrev)
for task, y in [("highlow", y_highlow), ("performance", y_perf)]:
    for name, m in models[task].items():
        m.fit(df[FEATURES], y)

# best model for each task (used as the default in the app)
key = {"units": "R2", "revenue": "R2", "highlow": "Accuracy", "performance": "Accuracy"}
best = {t: max(scores[t], key=lambda n: scores[t][n][key[t]]) for t in scores}

bundle = {
    "models": models,
    "scores": scores,
    "baseline": baseline,
    "best": best,
    "features": FEATURES,
    "features_rev": FEATURES_REV,
    "options": {c: sorted(df[c].unique().tolist()) for c in CAT},
    "limits": {"battery": (int(df.Battery_Capacity_kWh.min()), int(df.Battery_Capacity_kWh.max())),
               "discount": (int(df.Discount_Percentage.min()), int(df.Discount_Percentage.max()))},
    "cuts": {"median": median_units, "q33": q33, "q66": q66},
    "data": df.to_dict("list"),
}
joblib.dump(bundle, "ev_sales_model.pkl", compress=3)

for t, s in scores.items():
    print(t)
    for n, v in s.items():
        print("   ", n, {k: round(float(x), 3) for k, x in v.items()})
print("baseline", {k: round(float(v), 3) for k, v in baseline.items()})
print("best", best)
