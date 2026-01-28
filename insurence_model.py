# =========================================
# Insurance Cost Prediction - Linear Regression
# =========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# -----------------------------------------
# 1. Load dataset
# -----------------------------------------
df = pd.read_csv("insurance.csv")

# -----------------------------------------
# 2. Encode categorical columns
# -----------------------------------------
df["sex"] = df["sex"].map({"male": 0, "female": 1})
df["smoker"] = df["smoker"].map({"no": 0, "yes": 1})

df = pd.get_dummies(df, columns=["region"], drop_first=True)

# -----------------------------------------
# 3. Features & target
# -----------------------------------------
X = df.drop(columns=["charges"])
y = df["charges"]

# -----------------------------------------
# 4. Train-test split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------------
# 5. Train model
# -----------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------------------
# 6. Predict
# -----------------------------------------
y_pred = model.predict(X_test)

# -----------------------------------------
# 7. Evaluation
# -----------------------------------------
r2 = r2_score(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

n = X_test.shape[0]   # number of samples
p = X_test.shape[1]   # number of features

adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

# -----------------------------------------
# 8. Results
# -----------------------------------------
print("===== MODEL PERFORMANCE =====")
print(f"R2 Score       : {r2:.4f}")
print(f"Adjusted R2    : {adjusted_r2:.4f}")
print(f"RMSE           : {rmse:.2f}")
print("=============================")
