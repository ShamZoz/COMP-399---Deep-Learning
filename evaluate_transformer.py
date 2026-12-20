
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from stock_transformer import StockTransformer

# Load validation data
val_data = torch.load(
    "stock_val_data.pt",
    weights_only=True
)

X_val = val_data["X_val"]
y_val = val_data["y_val"].numpy()

# Load the best Transformer
model = StockTransformer()
model.load_state_dict(
    torch.load("best_stock_transformer.pth", weights_only=True)
)
model.eval()

# Make predictions
with torch.no_grad():
    logits = model(X_val).squeeze(1)
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).int().numpy()

# Calculate metrics
print("Transformer Validation Accuracy:",
      accuracy_score(y_val, predictions) * 100)

print("Transformer Precision:",
      precision_score(y_val, predictions, zero_division=0))

print("Transformer Recall:",
      recall_score(y_val, predictions, zero_division=0))

print("Transformer F1 Score:",
      f1_score(y_val, predictions, zero_division=0))
