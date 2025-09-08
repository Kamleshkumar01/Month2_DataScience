# Week 7 – ML starter (Linear Regression)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("../data/sales_sample.csv", parse_dates=["date"])

# Feature engineering: extract day-of-week from date
df["dow"] = pd.to_datetime(df["date"]).dt.dayofweek

X = df[["marketing_spend", "foot_traffic", "store_id", "dow"]]
y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
mse = mean_squared_error(y_test, preds)
r2 = r2_score(y_test, preds)

with open("metrics.txt","w") as f:
    f.write(f"MAE: {mae:.3f}\nMSE: {mse:.3f}\nR2: {r2:.4f}\n")

out = pd.DataFrame({"y_true": y_test.values, "y_pred": preds})
out.to_csv("predictions.csv", index=False)

print("Linear Regression complete.")
print(f"MAE={mae:.3f}, MSE={mse:.3f}, R2={r2:.4f}")
