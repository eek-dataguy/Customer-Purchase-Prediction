# =========================================
# Customer Purchase Prediction
# Step 2: Feature Engineering
# =========================================

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load cleaned dataset
df = pd.read_csv("../data/model_data.csv")

# -------------------------------
# Numerical feature scaling
# -------------------------------
# Scale numeric features to 0–1 range
num_cols = ["time_spent", "pages_viewed", "basket_value"]

scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# -------------------------------
# One-hot encode categorical features
# -------------------------------
df_encoded = pd.get_dummies(
    df,
    columns=["device_type", "customer_type"],
    prefix=["device_type", "customer_type"]
)

# -------------------------------
# Save feature-engineered dataset
# -------------------------------
df_encoded.to_csv("../data/input_model_features.csv", index=False)

model_feature_set = df_encoded
model_feature_set.head()
