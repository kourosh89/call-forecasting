import pandas as pd
import numpy as np
import os

# Generate timestamps for every minute
date_rng = pd.date_range(start='2025-01-01', end='2025-01-30 23:59', freq='min')

np.random.seed(42)
base = 20 + 5 * np.sin(2 * np.pi * date_rng.hour / 24)
weekend = (date_rng.dayofweek >= 5).astype(int)
weekly = 5 * weekend
noise = np.random.normal(loc=0.0, scale=3.0, size=len(date_rng))

# FIXED LINE:
answered_calls = pd.Series(base - weekly + noise).clip(lower=0).round().astype(int)

df = pd.DataFrame({'timestamp': date_rng, 'answered_calls': answered_calls})

output_path = os.path.join("data", "raw", "call_data.csv")
df.to_csv(output_path, index=False)

print(f"Data saved to {output_path} with {len(df)} rows.")