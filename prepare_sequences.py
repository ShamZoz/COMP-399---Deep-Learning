
import pandas as pd
import numpy as np

# Load the cleaned stock dataset
df = pd.read_csv(
    "stock_features_cleaned.csv",
    parse_dates=["Date"]
)

# Sort by stock and date
df = df.sort_values(
    ["Ticker", "Date"]
).reset_index(drop=True)

print("\nDataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nNumber of Stocks:")
print(df["Ticker"].nunique())

print("\nDate Range:")
print(df["Date"].min(), "to", df["Date"].max())

print("\nFirst Five Rows:")
print(df[["Date", "Ticker", "Adj Close", "Target"]].head())


# Step 3.2: Calculate market regimes from original data

original_df = df.copy()

# Get the complete S&P 500 history
market_df = (
    original_df[["Date", "SP500_Close"]]
    .drop_duplicates(subset=["Date"])
    .sort_values("Date")
    .copy()
)

# Calculate 126-trading-day market return
market_df["SP500_Return_126"] = (
    market_df["SP500_Close"].pct_change(
        periods=126,
        fill_method=None
    )
)

# Classify bull and bear markets
market_df["Market_Regime"] = np.where(
    market_df["SP500_Return_126"] > 0,
    "Bull",
    "Bear"
)

# Leave insufficient history unclassified
market_df.loc[
    market_df["SP500_Return_126"].isna(),
    "Market_Regime"
] = "Unknown"

# Merge market regimes into cleaned stock data
df = df.merge(
    market_df[["Date", "SP500_Return_126", "Market_Regime"]],
    on="Date",
    how="left",
    validate="many_to_one"
)

print("\nUpdated Market Regime Counts:")
print(df["Market_Regime"].value_counts())

print("\nMarket Regimes for All 20 Stocks:")
print(
    df.groupby("Ticker")
    .tail(3)[
        ["Date", "Ticker", "SP500_Return_126", "Market_Regime"]
    ]
    .to_string(index=False)
)


# Step 3.3: Explore VIX volatility data

print("\nVIX Summary Statistics:")
print(df["VIX_Close"].describe())

print("\nVIX Values for All 20 Stocks:")
print(
    df.groupby("Ticker")
    .tail(3)[
        ["Date", "Ticker", "VIX_Close"]
    ]
    .to_string(index=False)
)


# Step 3.4: Normalize MACD features

df["MACD_Relative"] = (
    df["MACD"] / df["Adj Close"]
)

df["MACD_Signal_Relative"] = (
    df["MACD_Signal"] / df["Adj Close"]
)

df["MACD_Histogram_Relative"] = (
    df["MACD_Histogram"] / df["Adj Close"]
)

print("\nNormalized MACD Features:")

print(
    df.groupby("Ticker")
    .tail(2)[
        [
            "Date",
            "Ticker",
            "MACD_Relative",
            "MACD_Signal_Relative",
            "MACD_Histogram_Relative"
        ]
    ]
    .to_string(index=False)
)

print("\nMissing Normalized MACD Values:")
print(
    df[
        [
            "MACD_Relative",
            "MACD_Signal_Relative",
            "MACD_Histogram_Relative"
        ]
    ].isna().sum()
)


# Step 3.5: Define model features and sequence length

FEATURE_COLUMNS = [
    "Daily_Return",
    "Volatility_5",
    "Volatility_10",
    "Volatility_20",
    "SMA_Relative_5",
    "SMA_Relative_20",
    "SMA_Relative_50",
    "RSI_14",
    "MACD_Relative",
    "MACD_Signal_Relative",
    "MACD_Histogram_Relative",
    "Relative_Volume"
]

SEQUENCE_LENGTH = 30

print("\nNumber of Model Features:", len(FEATURE_COLUMNS))
print("Sequence Length:", SEQUENCE_LENGTH)

print("\nFeatures:")
for feature in FEATURE_COLUMNS:
    print("-", feature)

print("\nMissing Feature Values:")
print(df[FEATURE_COLUMNS].isna().sum())


# Step 3.6: Test 30-day sequences with AAPL

aapl_df = (
    df[df["Ticker"] == "AAPL"]
    .sort_values("Date")
    .reset_index(drop=True)
)

X_aapl = []
y_aapl = []
dates_aapl = []

for i in range(SEQUENCE_LENGTH - 1, len(aapl_df)):

    # Current day and previous 29 trading days
    window = aapl_df.iloc[
        i - SEQUENCE_LENGTH + 1 : i + 1
    ]

    X_aapl.append(
        window[FEATURE_COLUMNS].to_numpy()
    )

    # Predict the next trading day's direction
    y_aapl.append(int(aapl_df.iloc[i]["Target"]))

    # Save prediction date for chronological evaluation
    dates_aapl.append(aapl_df.iloc[i]["Date"])

X_aapl = np.array(X_aapl)
y_aapl = np.array(y_aapl)

print("\nAAPL Sequence Shape:", X_aapl.shape)
print("AAPL Target Shape:", y_aapl.shape)

print("\nFirst Sequence:")
print("Starts:", aapl_df.iloc[0]["Date"])
print("Ends:", dates_aapl[0])
print("Target:", y_aapl[0])

print("\nFirst Sequence Dimensions:")
print(X_aapl[0].shape)

# Step 3.7: Build sequences for all 20 stocks


# Step 3.7: Create trading calendar

trading_dates = (
    original_df["Date"]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

calendar_positions = pd.Series(
    np.arange(len(trading_dates)),
    index=trading_dates
)


# Step 3.8: Build sequences for all 20 stocks


# Step 3.7: Create trading calendar

trading_dates = (
    original_df["Date"]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

calendar_positions = pd.Series(
    np.arange(len(trading_dates)),
    index=trading_dates
)

# Step 3.7: Create trading calendar


# Step 3.7: Create trading calendar

trading_dates = (
    original_df["Date"]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

calendar_positions = pd.Series(
    np.arange(len(trading_dates)),
    index=trading_dates
)

# Step 3.8: Build sequences for all 20 stocks


X_all = []
y_all = []
sequence_dates = []
sequence_tickers = []

skipped_windows = 0

for ticker, stock_df in df.groupby("Ticker"):

    stock_df = (
        stock_df.sort_values("Date")
        .reset_index(drop=True)
    )

    # Match dates to original trading calendar
    positions = stock_df["Date"].map(calendar_positions)

    for i in range(SEQUENCE_LENGTH - 1, len(stock_df)):

        start = i - SEQUENCE_LENGTH + 1

        # Make sure the 30 days are consecutive
        if (
            positions.iloc[i] - positions.iloc[start]
            != SEQUENCE_LENGTH - 1
        ):
            skipped_windows += 1
            continue

        window = stock_df.iloc[start:i + 1]

        X_all.append(
            window[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        )

        y_all.append(int(stock_df.iloc[i]["Target"]))

        sequence_dates.append(stock_df.iloc[i]["Date"])
        sequence_tickers.append(ticker)


X_all = np.array(X_all, dtype=np.float32)
y_all = np.array(y_all, dtype=np.int64)

print("\nAll-Stock Sequence Shape:", X_all.shape)
print("All-Stock Target Shape:", y_all.shape)

print("Number of Stocks:", len(set(sequence_tickers)))
print("Skipped Windows:", skipped_windows)

print("\nFirst Sequence:")
print("Ticker:", sequence_tickers[0])
print("Date:", sequence_dates[0])
print("Dimensions:", X_all[0].shape)

print("\nLast Sequence:")
print("Ticker:", sequence_tickers[-1])
print("Date:", sequence_dates[-1])


# Step 4.1: Find unique prediction dates

unique_dates = np.sort(
    pd.to_datetime(sequence_dates).unique()
)

print("\nTotal Unique Prediction Dates:", len(unique_dates))
print("First Prediction Date:", unique_dates[0])
print("Last Prediction Date:", unique_dates[-1])


# Step 4.2: Calculate chronological split boundaries

total_dates = len(unique_dates)

train_end = int(total_dates * 0.70)
val_end = int(total_dates * 0.85)

print("\nTraining Dates:", train_end)
print("Validation Dates:", val_end - train_end)
print("Testing Dates:", total_dates - val_end)


# Step 4.3: Create chronological data splits

# Find the dates where each split begins
train_cutoff = unique_dates[train_end]
val_cutoff = unique_dates[val_end]

# Convert sequence dates into a NumPy array
sequence_dates_array = np.array(
    sequence_dates,
    dtype="datetime64[ns]"
)

# Create masks for each dataset
train_mask = sequence_dates_array < train_cutoff

val_mask = (
    (sequence_dates_array >= train_cutoff) &
    (sequence_dates_array < val_cutoff)
)

test_mask = sequence_dates_array >= val_cutoff

# Separate the stock sequences
X_train = X_all[train_mask]
y_train = y_all[train_mask]

X_val = X_all[val_mask]
y_val = y_all[val_mask]

X_test = X_all[test_mask]
y_test = y_all[test_mask]

print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)

print("\nTotal Sequences:",
      len(X_train) + len(X_val) + len(X_test))


# Step 4.4: Verify chronological split boundaries

print("\nLast Training Date:", unique_dates[train_end - 1])
print("First Validation Date:", unique_dates[train_end])

print("\nLast Validation Date:", unique_dates[val_end - 1])
print("First Testing Date:", unique_dates[val_end])


# Step 4.5: Remove labels crossing split boundaries

train_mask = train_mask & (
    sequence_dates_array < unique_dates[train_end - 1]
)

val_mask = val_mask & (
    sequence_dates_array < unique_dates[val_end - 1]
)

# Rebuild datasets using the corrected masks
X_train = X_all[train_mask]
y_train = y_all[train_mask]

X_val = X_all[val_mask]
y_val = y_all[val_mask]

X_test = X_all[test_mask]
y_test = y_all[test_mask]

print("\nLeakage-Safe Training Shape:", X_train.shape)
print("Leakage-Safe Validation Shape:", X_val.shape)
print("Leakage-Safe Testing Shape:", X_test.shape)


# Step 4.6: Calculate training-only scaling statistics

train_mean = X_train.mean(axis=(0, 1))
train_std = X_train.std(axis=(0, 1))

# Prevent division by zero
train_std = np.where(train_std == 0, 1, train_std)

print("\nTraining Feature Means:")
print(train_mean)

print("\nTraining Feature Standard Deviations:")
print(train_std)

print("\nNumber of Features:", len(train_mean))


# Step 4.7 : Standardize features using training statistics

X_train_scaled = (X_train - train_mean) / train_std

X_val_scaled = (X_val - train_mean) / train_std

X_test_scaled = (X_test - train_mean) / train_std

print("\nScaled Training Shape:", X_train_scaled.shape)
print("Scaled Validation Shape:", X_val_scaled.shape)
print("Scaled Testing Shape:", X_test_scaled.shape)

print("\nScaled Training Mean:")
print(X_train_scaled.mean(axis=(0, 1)))

print("\nScaled Training Standard Deviation:")
print(X_train_scaled.std(axis=(0, 1)))


# Step 4.8: Check scaled datasets for invalid values

print("\nTraining Valid:",
      np.isfinite(X_train_scaled).all())

print("Validation Valid:",
      np.isfinite(X_val_scaled).all())

print("Testing Valid:",
      np.isfinite(X_test_scaled).all())


# Step 5.1: Convert NumPy arrays to PyTorch tensors
import torch

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

print("\nTraining Tensor Shape:", X_train_tensor.shape)
print("Training Target Shape:", y_train_tensor.shape)

print("\nValidation Tensor Shape:", X_val_tensor.shape)
print("Validation Target Shape:", y_val_tensor.shape)

print("\nTesting Tensor Shape:", X_test_tensor.shape)
print("Testing Target Shape:", y_test_tensor.shape)


# Step 5.2: Create PyTorch DataLoaders

from torch.utils.data import TensorDataset, DataLoader

# Combine inputs and labels
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

# Save test tensors for final model evaluation
torch.save(
    {
        "X_test": X_test_tensor,
        "y_test": y_test_tensor
    },
    "stock_test_data.pt"
)

print("Test dataset saved successfully!")
# Save training labels for baseline evaluation
torch.save(
    y_train_tensor,
    "stock_train_labels.pt"
)
print("Training labels saved successfully!")



# Save training features for Logistic Regression
torch.save(
    X_train_tensor,
    "stock_train_features.pt"
)

print("Training features saved successfully!")

# Save validation data for model evaluation
torch.save(
    {
        "X_val": X_val_tensor,
        "y_val": y_val_tensor
    },
    "stock_val_data.pt"
)
print("Validation dataset saved successfully!")

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

print("\nTraining Batches:", len(train_loader))
print("Validation Batches:", len(val_loader))
print("Testing Batches:", len(test_loader))


# Step 5.3: Inspect one training batch

batch_X, batch_y = next(iter(train_loader))

print("\nBatch Input Shape:", batch_X.shape)
print("Batch Target Shape:", batch_y.shape)

print("\nBatch Input Type:", batch_X.dtype)
print("Batch Target Type:", batch_y.dtype)


# Step 6.1: Test the Transformer with real stock data

from stock_transformer import StockTransformer

# Create the Transformer model
model = StockTransformer()

# Set the model to evaluation mode
model.eval()

# Pass one batch through the model
with torch.no_grad():
    predictions = model(batch_X)

print("\nTransformer Input Shape:", batch_X.shape)
print("Transformer Output Shape:", predictions.shape)


# Step 6.2: Set up binary classification loss

criterion = torch.nn.BCEWithLogitsLoss()

# Match target shape to model output shape
batch_y = batch_y.unsqueeze(1)

# Calculate initial loss
loss = criterion(predictions, batch_y)

print("\nInitial Loss:", loss.item())
print("Prediction Shape:", predictions.shape)
print("Target Shape:", batch_y.shape)


# Step 6.3: Set up the optimizer

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0001,
    weight_decay=0.01
)

print("\nOptimizer:", type(optimizer).__name__)
print("Learning Rate:", optimizer.param_groups[0]["lr"])
print("Weight Decay:", optimizer.param_groups[0]["weight_decay"])

# Step 7.2: Evaluate on validation data

model.eval()

total_val_loss = 0.0
correct_predictions = 0
total_predictions = 0

with torch.no_grad():
    for batch_X, batch_y in val_loader:

        batch_y = batch_y.unsqueeze(1)

        # Make predictions
        outputs = model(batch_X)

        # Calculate validation loss
        loss = criterion(outputs, batch_y)

        total_val_loss += loss.item() * batch_X.size(0)

        # Convert logits into binary predictions
        probabilities = torch.sigmoid(outputs)
        predicted_labels = (probabilities >= 0.5).float()

        # Count correct predictions
        correct_predictions += (
            predicted_labels == batch_y
        ).sum().item()

        total_predictions += batch_y.size(0)

average_val_loss = total_val_loss / len(val_dataset)
val_accuracy = correct_predictions / total_predictions

# Step 7.4: Calculate majority-class baseline

up_days = (y_val_tensor == 1).sum().item()
down_days = (y_val_tensor == 0).sum().item()

total_days = len(y_val_tensor)

up_percentage = up_days / total_days * 100
down_percentage = down_days / total_days * 100

baseline_accuracy = max(
    up_percentage,
    down_percentage
)

print("\nUp Labels (%):", up_percentage)
print("Down Labels (%):", down_percentage)
print("Majority Baseline Accuracy (%):", baseline_accuracy)


# Step 8.1: Configure multi-epoch training

NUM_EPOCHS = 10

train_losses = []
val_losses = []
val_accuracies = []

print("\nTraining Configuration")
print("Number of Epochs:", NUM_EPOCHS)
print("Training Batches:", len(train_loader))
print("Validation Batches:", len(val_loader))

# Step 7.4: Calculate majority-class baseline

up_days = (y_val_tensor == 1).sum().item()
down_days = (y_val_tensor == 0).sum().item()

total_days = len(y_val_tensor)

up_percentage = up_days / total_days * 100
down_percentage = down_days / total_days * 100

baseline_accuracy = max(
    up_percentage,
    down_percentage
)

print("\nUp Labels (%):", up_percentage)
print("Down Labels (%):", down_percentage)
print("Majority Baseline Accuracy (%):", baseline_accuracy)

# Step 8.2: Train and validate for 10 epochs
# Track the best validation loss
best_val_loss = float("inf")
NUM_EPOCHS = 10 
for epoch in range(NUM_EPOCHS):

    # TRAINING
    model.train()
    total_train_loss = 0.0

    for batch_X, batch_y in train_loader:
        batch_y = batch_y.unsqueeze(1)

        optimizer.zero_grad()

        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * batch_X.size(0)

    average_train_loss = total_train_loss / len(train_dataset)

    # VALIDATION
    model.eval()
    total_val_loss = 0.0
    correct_predictions = 0
    total_predictions = 0


    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_y = batch_y.unsqueeze(1)

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            total_val_loss += loss.item() * batch_X.size(0)

            probabilities = torch.sigmoid(outputs)
            predicted_labels = (probabilities >= 0.5).float()

            correct_predictions += (
                predicted_labels == batch_y
            ).sum().item()

            total_predictions += batch_y.size(0)

    average_val_loss = total_val_loss / len(val_dataset)
    val_accuracy = correct_predictions / total_predictions

# Save the best Transformer checkpoint
    if average_val_loss < best_val_loss:
        best_val_loss = average_val_loss

        torch.save(
            model.state_dict(),
            "best_stock_transformer.pth"
        )
        
        print(
        f"Best model saved at Epoch {epoch + 1}!"
        )
        


    # Save metrics
    train_losses.append(average_train_loss)
    val_losses.append(average_val_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
        f"Train Loss: {average_train_loss:.4f} | "
        f"Val Loss: {average_val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy * 100:.2f}%",
        flush=True
    )


# Step 8.3: Identify the best validation epoch

    best_epoch = np.argmin(val_losses)

    print("\nBest Epoch:", best_epoch + 1)
    print("Best Validation Loss:", val_losses[best_epoch])
    print(
    "Accuracy at Best Epoch (%):",
    val_accuracies[best_epoch] * 100
    )
