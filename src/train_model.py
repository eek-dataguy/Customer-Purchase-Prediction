# =========================================
# Customer Purchase Prediction
# Step 3: Neural Network Training (PyTorch)
# =========================================

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# -------------------------------
# Load datasets
# -------------------------------
train_df = pd.read_csv("../data/input_model_features.csv")
val_df = pd.read_csv("../data/validation_features.csv")

# -------------------------------
# Prepare training data
# -------------------------------
X_train = train_df.drop(columns=["customer_id", "purchase"])
y_train = train_df["purchase"]

X_val = val_df.drop(columns=["customer_id"])
val_customer_id = val_df["customer_id"]

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)

# -------------------------------
# Define neural network model
# -------------------------------
class PurchaseModel(nn.Module):
    """
    Simple feedforward neural network:
    - One hidden layer with ReLU activation
    - Sigmoid output for binary classification
    """
    def __init__(self, input_dim):
        super().__init__()
        self.hidden = nn.Linear(input_dim, 8)
        self.relu = nn.ReLU()
        self.output = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.hidden(x))
        x = self.sigmoid(self.output(x))
        return x

purchase_model = PurchaseModel(X_train_tensor.shape[1])

# -------------------------------
# Training setup
# -------------------------------
criterion = nn.BCELoss()
optimizer = optim.Adam(purchase_model.parameters(), lr=0.01)

# -------------------------------
# Train model
# -------------------------------
epochs = 100
for epoch in range(epochs):
    optimizer.zero_grad()
    predictions = purchase_model(X_train_tensor)
    loss = criterion(predictions, y_train_tensor)
    loss.backward()
    optimizer.step()

# -------------------------------
# Predict on validation data
# -------------------------------
with torch.no_grad():
    val_probs = purchase_model(X_val_tensor)
    val_preds = (val_probs >= 0.5).int().numpy().flatten()

# -------------------------------
# Save predictions
# -------------------------------
validation_predictions = pd.DataFrame({
    "customer_id": val_customer_id,
    "purchase": val_preds
})

validation_predictions.to_csv("../data/validation_predictions.csv", index=False)

validation_predictions.head()
