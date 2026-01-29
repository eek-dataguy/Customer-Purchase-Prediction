# =========================================
# Customer Purchase Prediction
# Step 1: Data Cleaning
# =========================================

import pandas as pd

# Load raw customer session data
raw_df = pd.read_csv("../data/raw_customer_data.csv")

# -------------------------------
# Inspect basic structure
# -------------------------------
# raw_df.info()
# raw_df.isna().sum()

# -------------------------------
# Data cleaning rules
# -------------------------------
# - customer_id: integer, no missing
# - time_spent: fill missing with median
# - pages_viewed: fill missing with mean
# - basket_value: fill missing with 0
# - device_type: fill missing with "Unknown"
# - customer_type: fill missing with "New"
# - purchase: ensure binary integer

clean_data = raw_df.copy()

clean_data["customer_id"] = clean_data["customer_id"].astype(int)

clean_data["time_spent"] = clean_data["time_spent"].fillna(
    clean_data["time_spent"].median()
)

clean_data["pages_viewed"] = clean_data["pages_viewed"].fillna(
    clean_data["pages_viewed"].mean()
).astype(int)

clean_data["basket_value"] = clean_data["basket_value"].fillna(0)

clean_data["device_type"] = clean_data["device_type"].fillna("Unknown")

clean_data["customer_type"] = clean_data["customer_type"].fillna("New")

clean_data["purchase"] = clean_data["purchase"].astype(int)

# -------------------------------
# Save cleaned dataset
# -------------------------------
clean_data.to_csv("../data/model_data.csv", index=False)

clean_data.head()
