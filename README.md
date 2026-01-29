# Customer Purchase Prediction (Neural Network)

## 📌 Project Overview
This project builds a neural network model to predict whether a customer will make a purchase based on their browsing behavior on an e-commerce platform.

The work simulates a real-world business scenario for a fast-growing international retailer and demonstrates end-to-end machine learning workflow:
- Data cleaning
- Feature engineering
- Neural network modeling using PyTorch
- Model inference on unseen validation data

---

## 🧠 Business Problem
RetailTech Solutions wants to improve customer purchase prediction to:
- Optimize marketing campaigns
- Improve personalization
- Increase conversion rates in new markets

---

## 📊 Dataset Description

| Column Name      | Description |
|------------------|-------------|
| customer_id      | Unique customer identifier |
| time_spent       | Minutes spent on website |
| pages_viewed     | Number of pages viewed |
| basket_value     | Value of items in basket |
| device_type      | Device used (Mobile, Desktop, Tablet) |
| customer_type    | New or Returning customer |
| purchase         | Target variable (1 = Purchase, 0 = No Purchase) |

---

## ⚙️ Data Processing

### 1. Data Cleaning
- Imputed missing numerical values (median / mean)
- Filled categorical missing values with defaults
- Ensured correct data types

### 2. Feature Engineering
- Min–Max scaling for numerical features
- One-hot encoding for categorical features

---

## 🤖 Model Architecture (PyTorch)

- Input layer: engineered features
- Hidden layer: 8 units, ReLU activation
- Output layer: 1 unit, Sigmoid activation
- Loss function: Binary Cross Entropy
- Optimizer: Adam

---

## 📈 Model Output
The trained model predicts customer purchases on a validation dataset and outputs:

```text
customer_id | purchase
