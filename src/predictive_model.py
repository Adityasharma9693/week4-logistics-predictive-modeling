import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/simulated_logistics_dataset.csv")

X = df.drop(columns=["Delivery_Time_min"])
y = df["Delivery_Time_min"]

categorical = ["Traffic_Level", "Weather", "Vehicle_Type", "Priority", "Weekday"]
numeric = [c for c in X.columns if c not in categorical]

prep = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.20, random_state=42
)

def evaluate(model, name):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"\n{name}")
    print("MAE :", round(mean_absolute_error(y_test, pred), 2))
    print("RMSE:", round(mean_squared_error(y_test, pred) ** .5, 2))
    print("R2  :", round(r2_score(y_test, pred), 3))
    return model

linear = Pipeline([
    ("prep", prep),
    ("model", LinearRegression())
])

rf = Pipeline([
    ("prep", prep),
    ("model", RandomForestRegressor(
        n_estimators=250, random_state=42, n_jobs=-1
    ))
])

evaluate(linear, "Linear Regression")
evaluate(rf, "Random Forest")

# Cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_rmse = -cross_val_score(
    rf, X, y, cv=kf, scoring="neg_root_mean_squared_error"
)
print("\n5-Fold CV RMSE:", round(cv_rmse.mean(), 2))

# Hyperparameter tuning
grid = {
    "model__n_estimators": [150, 250],
    "model__max_depth": [None, 12, 20],
    "model__min_samples_leaf": [1, 2]
}

search = GridSearchCV(
    rf, grid, cv=3,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)
search.fit(X_train, y_train)

best = search.best_estimator_
pred = best.predict(X_test)

print("\nBest Parameters:", search.best_params_)
print("Tuned MAE :", round(mean_absolute_error(y_test, pred), 2))
print("Tuned RMSE:", round(mean_squared_error(y_test, pred) ** .5, 2))
print("Tuned R2  :", round(r2_score(y_test, pred), 3))

# Identify high-risk shipments
all_pred = best.predict(X)
risk = df.copy()
risk["Predicted_Delivery_Time_min"] = all_pred
threshold = risk["Predicted_Delivery_Time_min"].quantile(.90)
risk["High_Risk"] = risk["Predicted_Delivery_Time_min"] >= threshold

risk.to_csv("outputs/predicted_shipments.csv", index=False)
print("High-risk threshold:", round(threshold, 2), "minutes")
print("High-risk shipments:", int(risk["High_Risk"].sum()))
