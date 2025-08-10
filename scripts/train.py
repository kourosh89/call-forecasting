# scripts/train.py
import pandas as pd, numpy as np, mlflow, mlflow.xgboost, pickle, json, os
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

mlflow.set_tracking_uri("file:///E:/MLOPS/mlruns")
mlflow.set_experiment("call-volume-short")

df = pd.read_csv("data/processed/processed_calls.csv", parse_dates=["timestamp"])
df = df.sort_values("timestamp")
y  = df["answered_calls"].values
X  = df.drop(columns=["timestamp","answered_calls"]).values

split = int(len(df)*0.8)
Xtr, ytr = X[:split], y[:split]
Xval, yval = X[split:], y[split:]

mlflow.xgboost.autolog(log_input_examples=False, log_model_signatures=False)

best = {"rmse": float("inf"), "depth": None, "model": None}
for depth in [3, 5, 7]:
    with mlflow.start_run(run_name=f"depth-{depth}"):
        m = XGBRegressor(max_depth=depth, n_estimators=200, random_state=42)
        m.fit(Xtr, ytr)
        rmse = float(np.sqrt(mean_squared_error(yval, m.predict(Xval))))
        mlflow.log_metric("rmse", rmse)
        if rmse < best["rmse"]:
            best.update({"rmse": rmse, "depth": depth, "model": m})

# save best model + metrics
os.makedirs("models", exist_ok=True)
os.makedirs("metrics", exist_ok=True)
with open("models/best_xgb.pkl", "wb") as f: pickle.dump(best["model"], f)
with open("metrics/best_metrics.json", "w", encoding="utf-8") as f:
    json.dump({"rmse": best["rmse"], "depth": best["depth"]}, f, indent=2)
print("Saved best model → models/best_xgb.pkl")
print("Saved metrics     → metrics/best_metrics.json")
