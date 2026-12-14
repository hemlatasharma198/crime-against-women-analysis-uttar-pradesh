"""Rebuild every file the app reads from up_women_crime.csv.  Run: python build_data.py"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from districts import merge_districts

CRIMES = [
    "Rape", "Kidnapping_Abduction", "Dowry_Deaths", "Assault_to_outrage_her_modesty",
    "Insult_to_modesty_of_Women", "Cruelty_by_Husband_or_his_Relatives", "Importation_Girls",
]

df = merge_districts(pd.read_csv("up_women_crime.csv"))
df.to_csv("up_women_crime.csv", index=False)

# ---- District profile: percentile ranks in the latest year, and 3-year trends ----
old = pd.read_csv("district_risk_profile.csv")
focus = {}
for i in (1, 2, 3):
    focus.update(dict(zip(old[f"Top {i} Crime"], old[f"Top {i} Preventive Focus"])))

last_year = int(df["Year"].max())
latest = df[df["Year"] == last_year].set_index("district")
ranks = (latest[CRIMES + ["total_crime"]].rank(pct=True) * 100).round(1)


def trend(history, col):
    """Average of the last 3 years against the 3 years before; blank if data is missing."""
    recent = history[history["Year"] > last_year - 3][col]
    before = history[history["Year"].between(last_year - 5, last_year - 3)][col]
    if len(recent) < 3 or len(before) < 3 or before.mean() == 0:
        return np.nan
    return round((recent.mean() / before.mean() - 1) * 100, 1)


rows = []
for district, values in latest.iterrows():
    history = df[df["district"] == district]
    score = ranks.loc[district, "total_crime"]
    band = "Higher" if score > 66.7 else "Moderate" if score > 33.3 else "Lower"
    row = {
        "District": district,
        "Overall Risk Indicator": score,
        "Historical Burden Band": f"{band} Historical Burden",
        "Overall Trend Change %": trend(history, "total_crime"),
    }
    top = values[CRIMES].astype(float).sort_values(ascending=False).head(3)
    for i, crime in enumerate(top.index, 1):
        row[f"Top {i} Crime"] = crime
        row[f"Top {i} Indicator"] = ranks.loc[district, crime]
        row[f"Top {i} Trend %"] = trend(history, crime)
        row[f"Top {i} Preventive Focus"] = focus[crime]
    rows.append(row)
pd.DataFrame(rows).sort_values("Overall Risk Indicator", ascending=False).to_csv(
    "district_risk_profile.csv", index=False
)

# ---- Model, checked against a "same as last year" baseline ----
ml = df.sort_values(["district", "Year"]).reset_index(drop=True)
for col in CRIMES + ["total_crime"]:
    ml[f"previous_{col}"] = ml.groupby("district")[col].shift(1)
ml = ml.dropna().reset_index(drop=True)
features = [f"previous_{c}" for c in CRIMES + ["total_crime"]]
train, test = ml[ml["Year"] <= 2011], ml[ml["Year"] > 2011]

model = RandomForestRegressor(n_estimators=300, random_state=42, max_depth=10)
model.fit(train[features], train["total_crime"])
pred = model.predict(test[features])


def scores(p):
    y = test["total_crime"]
    return [mean_absolute_error(y, p), np.sqrt(mean_squared_error(y, p)), r2_score(y, p)]


metrics = pd.DataFrame(
    {"Metric": ["MAE", "RMSE", "R2 Score"], "Value": scores(pred),
     "Baseline": scores(test["previous_total_crime"])}
)
metrics.to_csv("model_performance.csv", index=False)
pd.DataFrame(
    {"Year": test["Year"], "District": test["district"],
     "Actual Crime": test["total_crime"], "Predicted Crime": pred}
).to_csv("prediction_comparison.csv", index=False)
pd.DataFrame(
    {"Feature": features, "Importance": model.feature_importances_}
).sort_values("Importance", ascending=False).to_csv("feature_importance.csv", index=False)
joblib.dump(model, "crime_prediction_model.pkl", compress=3)

print(df["district"].nunique(), "districts,", len(df), "rows,", len(test), "test rows")
print(metrics.to_string(index=False))
