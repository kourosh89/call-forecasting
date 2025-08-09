# scripts/preprocess.py

import pandas as pd
import numpy as np
import os

# Load raw data
df = pd.read_csv("data/raw/call_data.csv", parse_dates=["timestamp"])

# Sort and reset index (always good for time series)
df = df.sort_values("timestamp").reset_index(drop=True)

# Create lag features
df["lag_1"] = df["answered_calls"].shift(1)
df["lag_2"] = df["answered_calls"].shift(2)

# Create rolling features
df["rolling_mean_3"] = df["answered_calls"].rolling(window=3).mean()
df["rolling_std_3"] = df["answered_calls"].rolling(window=3).std()

# Time-based features
df["hour"] = df["timestamp"].dt.hour
df["dayofweek"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = df["dayofweek"].isin([5,6]).astype(int)

# Drop rows with NaNs from rolling and lag
df = df.dropna().reset_index(drop=True)

# Save processed data
os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/processed_calls.csv", index=False)
print("✅ Preprocessed data saved to data/processed/processed_calls.csv")
