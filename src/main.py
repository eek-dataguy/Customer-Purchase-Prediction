"""
Customer Purchase Prediction
End-to-End Pipeline

Steps:
1. Load and clean raw data
2. Feature engineering (scaling + encoding)
3. Train a neural network using PyTorch
4. Generate purchase predictions for validation data
"""

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler


# ==============================
# 1. DATA CLEANING
# ==============================

def clean_data(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Load raw customer data and clean it according to business rules.
    """
    df = pd.read_csv(input_path)

    # Fix data types
    df["customer_id"] = df["customer_id"].astype(int)
    df["purchase"] = df["purchase"].astype(int)

    # Handle missing values
    df["time_spent"] = df["time_spent"].fillna(df["time_spent"].median())
    df["pages_viewed"] = df["pages_viewed"].fillna(df["pages_viewed"].mean()).astype(int)
    df["basket_value"] = df["basket_value"].fillna(0)

    df["device_type"] = df["device_type"].fillna("Unknown")
    df["customer_type"] = df["customer_type"].fillna("New")

    # Save cleaned data
    df.to_csv(output_path, index=False)

    return df


# ==============================
# 2. FEATURE ENGINEERING
# ==============================

def engineer_features(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Scale numerical features and one-hot encode categorical features.
    """
    df = pd.read_csv(input_path)

    # Scale numeric features
    numeric_features = ["time_spent", "pages_viewed", "basket_value"]
    scaler = MinMaxScaler()
    df[numeric_features] = scaler.fit_transform(df[numeric_features])

    # One-hot encode categorical features
    df_encoded = pd.get_dummies(
        df,
        columns=["device_type", "customer_type"],
        prefix=["device_type", "customer_type"]
    )

    # Save feature-engineered data
    df_encoded.to_csv(output_path, index=False)

    return df_encoded


# ==============================
# 3. MODEL DEFINITION
# ==============================

class PurchaseModel(nn.Module):
    """
    Simple feedforward neural network for binary classification.
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.hidden = nn.Linear(input_dim, 8)
        self.relu = nn.ReLU()
        self.output = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.hidden(x))
        x = self.sigmoid(self.output(x))
        return x


# ==============================
# 4. TRAIN & PREDICT
# ==============================

def train_and_predict(
    train_path: str,
    validation_path: str,
    output_path: str,
    epochs: int = 100
) -> pd.DataFrame:
    """
    Train neural network and generate predictions for validation data.
    """
    # Load datasets
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(validation_path)

    # Prepare training data
    X_train = train_df.drop(columns=["customer_id", "purchase"])
    y_train = train_df["purchase"]

    X_val = val_df.drop(columns=["customer_id"])
    val_customer_id = val_df["customer_id"]

    # Convert to tensors
    X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)

    # Initialize model
    model = PurchaseModel(X_train_tensor.shape[1])

    # Training setup
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Train model
    for _ in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

    # Predict on validation data
    with torch.no_grad():
        probabilities = model(X_val_tensor)
        predictions = (probabilities >= 0.5).int().numpy().flatten()

    # Save predictions
    validation_predictions = pd.DataFrame({
        "customer_id": val_customer_id,
        "purchase": predictions
    })

    validation_predictions.to_csv(output_path, index=False)

    return validation_predictions


# ==============================
# 5. MAIN ENTRY POINT
# ==============================

def main():
    """
    Run the full pipeline.
    """
    # Paths
    RAW_DATA = "data/raw_customer_data.csv"
    CLEAN_DATA = "data/model_data.csv"
    FEATURE_DATA = "data/input_model_features.csv"
    VALIDATION_DATA = "data/validation_features.csv"
    OUTPUT_PREDICTIONS = "data/validation_predictions.csv"

    # Execute pipeline
    clean_data(RAW_DATA, CLEAN_DATA)
    engineer_features(CLEAN_DATA, FEATURE_DATA)
    train_and_predict(FEATURE_DATA, VALIDATION_DATA, OUTPUT_PREDICTIONS)

    print("✅ Pipeline completed successfully.")


if __name__ == "__main__":
    main()
