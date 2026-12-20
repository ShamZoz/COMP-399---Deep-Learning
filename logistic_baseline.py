import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load training data
X_train = torch.load(
    "stock_train_features.pt",
    weights_only=True
).numpy()

y_train = torch.load(
    "stock_train_labels.pt",
    weights_only=True
).numpy()

# Use the most recent day of each 30-day sequence
X_train = X_train[:, -1, :]

# Create and train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate training accuracy
predictions = model.predict(X_train)
accuracy = accuracy_score(y_train, predictions)

print("Logistic Regression Training Accuracy:", accuracy * 100)


# Load validation dataset
val_data = torch.load(
    "stock_val_data.pt",
    weights_only=True
)

X_val = val_data["X_val"].numpy()
y_val = val_data["y_val"].numpy()

# Use the most recent day
X_val = X_val[:, -1, :]

# Make predictions
val_predictions = model.predict(X_val)

# Evaluate validation performance
from sklearn.metrics import precision_score, recall_score, f1_score

print("Validation Accuracy:", accuracy_score(y_val, val_predictions) * 100)
print("Validation Precision:", precision_score(y_val, val_predictions, zero_division=0))
print("Validation Recall:", recall_score(y_val, val_predictions, zero_division=0))
print("Validation F1 Score:", f1_score(y_val, val_predictions, zero_division=0))

results = {
    "Model": ["Logistic Regression"],
    "Training_Accuracy": [accuracy * 100],
    "Validation_Accuracy": [
        accuracy_score(y_val, val_predictions) * 100
    ],
    "Precision": [
        precision_score(y_val, val_predictions, zero_division=0)
    ],
    "Recall": [
        recall_score(y_val, val_predictions, zero_division=0)
    ],
    "F1_Score": [
        f1_score(y_val, val_predictions, zero_division=0)
    ]
}

df = pd.DataFrame(results)

df.to_csv("logistic_regression_results.csv", index=False)

print("Results saved successfully!")