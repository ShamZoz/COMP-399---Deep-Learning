
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from stock_lstm import StockLSTM

# Load training data
X_train = torch.load("stock_train_features.pt", weights_only=True)
y_train = torch.load("stock_train_labels.pt", weights_only=True)

# Load validation data
val_data = torch.load("stock_val_data.pt", weights_only=True)
X_val = val_data["X_val"]
y_val = val_data["y_val"]

# Create DataLoaders
train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=64,
    shuffle=False
)

# Initialize model
model = StockLSTM()

# Loss function and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0001,
    weight_decay=0.01
)

print("Training Batches:", len(train_loader))
print("Validation Batches:", len(val_loader))
print("LSTM model initialized successfully!")

# Train LSTM for 10 epochs
NUM_EPOCHS = 10
best_val_loss = float("inf")

for epoch in range(NUM_EPOCHS):

    # Training
    model.train()
    total_train_loss = 0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()

        predictions = model(batch_X).squeeze(1)
        loss = criterion(predictions, batch_y)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    # Validation
    model.eval()
    total_val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            predictions = model(batch_X).squeeze(1)

            loss = criterion(predictions, batch_y)
            total_val_loss += loss.item()

            probabilities = torch.sigmoid(predictions)
            predicted_labels = (probabilities >= 0.5).float()

            correct += (predicted_labels == batch_y).sum().item()
            total += batch_y.size(0)

    avg_val_loss = total_val_loss / len(val_loader)
    val_accuracy = 100 * correct / total

    # Save best model based on validation loss
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "best_stock_lstm.pth")
        print("Best LSTM model saved!")

    print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
    print(f"Training Loss: {avg_train_loss:.4f}")
    print(f"Validation Loss: {avg_val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
