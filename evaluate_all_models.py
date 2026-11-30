
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from stock_lstm import StockLSTM
from stock_transformer import StockTransformer

# Load training data for Logistic Regression
X_train = torch.load(
    "stock_train_features.pt", weights_only=True
).numpy()[:, -1, :]

y_train = torch.load(
    "stock_train_labels.pt", weights_only=True
).numpy()

# Load untouched test data
test_data = torch.load(
    "stock_test_data.pt", weights_only=True
)

X_test = test_data["X_test"]
y_test = test_data["y_test"].numpy()

def evaluate(name, predictions):
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, predictions) * 100)
    print("Precision:", precision_score(y_test, predictions, zero_division=0))
    print("Recall:", recall_score(y_test, predictions, zero_division=0))
    print("F1 Score:", f1_score(y_test, predictions, zero_division=0))

# 1. Logistic Regression
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(
    X_test.numpy()[:, -1, :]
)

evaluate("Logistic Regression", logistic_predictions)

# 2. LSTM
lstm_model = StockLSTM()
lstm_model.load_state_dict(
    torch.load("best_stock_lstm.pth", weights_only=True)
)
lstm_model.eval()

with torch.no_grad():
    lstm_logits = lstm_model(X_test).squeeze(1)
    lstm_predictions = (
        torch.sigmoid(lstm_logits) >= 0.5
    ).int().numpy()

evaluate("LSTM", lstm_predictions)

# 3. Transformer
transformer_model = StockTransformer()
transformer_model.load_state_dict(
    torch.load("best_stock_transformer.pth", weights_only=True)
)
transformer_model.eval()

with torch.no_grad():
    transformer_logits = transformer_model(X_test).squeeze(1)
    transformer_predictions = (
        torch.sigmoid(transformer_logits) >= 0.5
    ).int().numpy()

evaluate("Transformer", transformer_predictions)

# Majority-class benchmark
majority_class = int(y_train.mean() >= 0.5)
majority_predictions = (
    torch.full((len(y_test),), majority_class).numpy()
)

evaluate("Training-Majority Baseline", majority_predictions)
