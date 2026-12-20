import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import copy
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score
)
from stock_lstm import StockLSTM
from stock_transformer import StockTransformer
# Load the cleaned dataset
df = pd.read_csv(
    "stock_features_cleaned.csv",
    parse_dates=["Date"]
)

# Sort chronologically
df = df.sort_values(
    ["Date", "Ticker"]
).reset_index(drop=True)


# Remove observations without a valid next-day price
df["Next_Close"] = (
    df.groupby("Ticker")["Adj Close"].shift(-1)
)
invalid_rows = df["Next_Close"].isna().sum()

df = df.dropna(subset=["Next_Close"]).copy()

print("Removed invalid final-day labels:", invalid_rows)
print("Remaining Dataset Shape:", df.shape)
print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)
print("Date Range:", df["Date"].min(), "to", df["Date"].max())

# Create relative MACD features
df["MACD_Relative"] = df["MACD"] / df["Adj Close"]

df["MACD_Signal_Relative"] = (
    df["MACD_Signal"] / df["Adj Close"]
)

df["MACD_Histogram_Relative"] = (
    df["MACD_Histogram"] / df["Adj Close"]
)

print("Relative MACD features created!")
# Model input features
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

print("\nNumber of features:", len(FEATURE_COLUMNS))

# Verify all required features exist
missing_features = [
    col for col in FEATURE_COLUMNS
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing feature columns: {missing_features}"
    )

print("All required features found!")

# Build 30-day sequences
X_all = []
y_all = []
sequence_dates = []
sequence_tickers = []

# Map each trading date to its calendar position
trading_dates = (
    df["Date"].drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

calendar_positions = pd.Series(
    np.arange(len(trading_dates)),
    index=trading_dates
)

for ticker, stock_df in df.groupby("Ticker"):
    stock_df = stock_df.sort_values("Date").reset_index(drop=True)
    positions = stock_df["Date"].map(calendar_positions)

    for i in range(SEQUENCE_LENGTH - 1, len(stock_df)):
        start = i - SEQUENCE_LENGTH + 1

        # Skip windows with missing trading dates
        if positions.iloc[i] - positions.iloc[start] != SEQUENCE_LENGTH - 1:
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
sequence_dates = pd.to_datetime(sequence_dates)
sequence_tickers = np.array(sequence_tickers)

print("\nSequences created successfully!")
print("X shape:", X_all.shape)
print("y shape:", y_all.shape)
print("Sequence dates:", len(sequence_dates))
print("Sequence tickers:", len(sequence_tickers))

# Select available hardware
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)


# Train and evaluate neural networks
def train_neural_model(
    model,
    X_train, y_train,
    X_val, y_val,
    X_test,
    epochs=2,
    batch_size=128
):

    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Convert NumPy arrays into PyTorch tensors
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    best_loss = float("inf")
    best_weights = None
    patience = 2
    counter = 0

    # Training loop
    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for inputs, targets in train_loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(inputs).squeeze(-1)

            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(targets)

        train_loss = total_loss / len(train_dataset)

        # Validation
        model.eval()
        val_loss = 0

        with torch.no_grad():

            for inputs, targets in val_loader:

                inputs = inputs.to(device)
                targets = targets.to(device)

                outputs = model(inputs).squeeze(-1)

                loss = criterion(outputs, targets)

                val_loss += loss.item() * len(targets)

        val_loss /= len(val_dataset)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        # Early stopping
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            counter = 0

        else:
            counter += 1

            if counter >= patience:
                print("Early stopping activated.")
                break

    # Restore best validation weights
    if best_weights is None:
        raise ValueError("No valid model weights were saved.")

    model.load_state_dict(best_weights)

    # Generate test probabilities
    model.eval()

    probabilities = []

    test_tensor = torch.tensor(
        X_test, dtype=torch.float32
    )

    test_loader = DataLoader(
        test_tensor,
        batch_size=batch_size,
        shuffle=False
    )

    with torch.no_grad():

        for inputs in test_loader:

            inputs = inputs.to(device)

            outputs = model(inputs).squeeze(-1)

            probs = torch.sigmoid(outputs)

            probabilities.extend(
                probs.cpu().numpy()
            )

    return np.array(probabilities)


# Walk-forward configuration
START_TEST_YEAR = 2015
END_TEST_YEAR = 2025

# Store walk-forward results
walk_forward_results = []
all_predictions = []


# Generate expanding-window folds
for test_year in range(START_TEST_YEAR, END_TEST_YEAR + 1):
      

    # Training: all years before validation
    train_df = df[df["Date"].dt.year < test_year - 1]

    # Validation: year before testing
    val_df = df[df["Date"].dt.year == test_year - 1]

    # Testing: current test year
    test_df = df[df["Date"].dt.year == test_year]

    if train_df.empty or val_df.empty or test_df.empty:
        continue

    # Prevent next-day labels from crossing split boundaries
    last_train_date = train_df["Date"].max()
    last_val_date = val_df["Date"].max()

    train_df = train_df[
        train_df["Date"] < last_train_date
    ].copy()

    val_df = val_df[
        val_df["Date"] < last_val_date
    ].copy()

    # Assign sequences to walk-forward periods
    train_mask = sequence_dates.isin(train_df["Date"])
    val_mask = sequence_dates.isin(val_df["Date"])
    test_mask = sequence_dates.isin(test_df["Date"])

    X_train = X_all[train_mask]
    y_train = y_all[train_mask]

    X_val = X_all[val_mask]
    y_val = y_all[val_mask]

    X_test = X_all[test_mask]
    y_test = y_all[test_mask]

    print("\nSequence counts for", test_year)
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)


    # Calculate statistics with higher numerical precision
    train_mean = X_train.mean(axis=(0, 1), dtype=np.float64)
    train_std = X_train.std(axis=(0, 1), dtype=np.float64)

    # Prevent division by zero
    train_std[train_std == 0] = 1.0

    # Apply training-only scaling
    X_train_scaled = (
        (X_train - train_mean) / train_std
    ).astype(np.float32)

    X_val_scaled = (
        (X_val - train_mean) / train_std
    ).astype(np.float32)

    X_test_scaled = (
        (X_test - train_mean) / train_std
    ).astype(np.float32)

    # Prevent division by zero
    train_std[train_std == 0] = 1.0

    # Apply training statistics to all three datasets
    X_train_scaled = (X_train - train_mean) / train_std
    X_val_scaled = (X_val - train_mean) / train_std
    X_test_scaled = (X_test - train_mean) / train_std

    print("\nScaling verification for", test_year)
    print("Training mean:", round(float(X_train_scaled.mean()), 4))
    print("Training std:", round(float(X_train_scaled.std()), 4))

    print("Validation shape:", X_val_scaled.shape)
    print("Testing shape:", X_test_scaled.shape)

    # Verify scaled datasets contain valid values
    print("\nData quality check for", test_year)

    print("Training finite:", np.isfinite(X_train_scaled).all())
    print("Validation finite:", np.isfinite(X_val_scaled).all())
    print("Testing finite:", np.isfinite(X_test_scaled).all())

    # Check standardization for each feature
    feature_means = X_train_scaled.mean(axis=(0, 1))
    feature_stds = X_train_scaled.std(axis=(0, 1))

    print("Maximum absolute feature mean:",
          np.max(np.abs(feature_means)))

    print("Feature standard deviations:",
          np.round(feature_stds, 4))

    print("\nAfter removing boundary dates:")
    print("Training Rows:", len(train_df))
    print("Validation Rows:", len(val_df))
    print("Testing Rows:", len(test_df))

    # LOGISTIC REGRESSION
    
    print("\nTraining Logistic Regression...")

    # Use the most recent day of each sequence
    X_train_lr = X_train_scaled[:, -1, :]
    X_test_lr = X_test_scaled[:, -1, :]

    # Create and train the model
    lr_model = LogisticRegression(
        max_iter=2000,
        random_state=42
    )

    lr_model.fit(X_train_lr, y_train)

    # Generate predictions
    lr_predictions = lr_model.predict(X_test_lr)

    lr_probabilities = lr_model.predict_proba(
        X_test_lr
    )[:, 1]

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, lr_predictions)

    precision = precision_score(
        y_test, lr_predictions, zero_division=0
    )

    recall = recall_score(
        y_test, lr_predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, lr_predictions, zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test, lr_predictions
    )

    auc = (
        roc_auc_score(y_test, lr_probabilities)
        if len(np.unique(y_test)) > 1
        else np.nan
    )

    # Display results
    print("\nLogistic Regression Results")
    print("Test Year:", test_year)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))
    print("ROC-AUC:", round(auc, 4))

    # Store yearly performance
    walk_forward_results.append({
        "Year": test_year,
        "Model": "Logistic Regression",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Balanced Accuracy": balanced_acc,
        "ROC-AUC": auc
    })

    # Store individual predictions
    prediction_df = pd.DataFrame({
        "Date": sequence_dates[test_mask],
        "Ticker": sequence_tickers[test_mask],
        "Year": test_year,
        "Model": "Logistic Regression",
        "Actual": y_test,
        "Prediction": lr_predictions,
        "Probability": lr_probabilities
    })

    all_predictions.append(prediction_df)

    # Save progress after every fold
    pd.DataFrame(walk_forward_results).to_csv(
        "walk_forward_results.csv",
        index=False
    )

    pd.concat(
        all_predictions,
        ignore_index=True
    ).to_csv(
        "walk_forward_predictions.csv",
        index=False
    )

    print(f"Results saved for {test_year}!")

    
    # LSTM AND TRANSFORMER

    neural_models = {
        "LSTM": StockLSTM,
        "Transformer": StockTransformer
    }

    for model_name, model_class in neural_models.items():

        print(f"\nTraining {model_name} for {test_year}...")

        # Initialize fresh model for each fold
        torch.manual_seed(42)

        model = model_class()

        probabilities = train_neural_model(
            model,
            X_train_scaled,
            y_train,
            X_val_scaled,
            y_val,
            X_test_scaled,
            epochs=10
        )

        # Convert probabilities into binary predictions
        predictions = (probabilities >= 0.5).astype(int)

        # Calculate performance metrics
        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        balanced_acc = balanced_accuracy_score(
            y_test, predictions
        )

        auc = (
            roc_auc_score(y_test, probabilities)
            if len(np.unique(y_test)) > 1
            else np.nan
        )

        # Display results
        print(f"\n{model_name} Results")
        print("Test Year:", test_year)
        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print("Balanced Accuracy:", round(balanced_acc, 4))
        print("ROC-AUC:", round(auc, 4))

        # Store yearly results
        walk_forward_results.append({
            "Year": test_year,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "Balanced Accuracy": balanced_acc,
            "ROC-AUC": auc
        })

        # Store individual predictions
        prediction_df = pd.DataFrame({
            "Date": sequence_dates[test_mask],
            "Ticker": sequence_tickers[test_mask],
            "Year": test_year,
            "Model": model_name,
            "Actual": y_test,
            "Prediction": predictions,
            "Probability": probabilities
        })

        all_predictions.append(prediction_df)

        # Save progress after each model
        pd.DataFrame(walk_forward_results).to_csv(
            "walk_forward_results.csv",
            index=False
        )

        pd.concat(
            all_predictions,
            ignore_index=True
        ).to_csv(
            "walk_forward_predictions.csv",
            index=False
        )

        print(f"{model_name} results saved successfully!")

        del model



print(f"\nWalk-Forward Fold: {test_year}")

print(
        "Training:",
        train_df["Date"].min().date(),
        "to",
        train_df["Date"].max().date()
    )

print(
        "Validation:",
        val_df["Date"].min().date(),
        "to",
        val_df["Date"].max().date()
    )

print(
        "Testing:",
        test_df["Date"].min().date(),
        "to",
        test_df["Date"].max().date()
    )

print("Training Rows:", len(train_df))
print("Validation Rows:", len(val_df))
print("Testing Rows:", len(test_df))

    # Verify chronological order
assert train_df["Date"].max() < val_df["Date"].min()
assert val_df["Date"].max() < test_df["Date"].min()

print("\nWalk-forward date verification complete!")


print("\nChecking target alignment:")

aapl = df[df["Ticker"] == "AAPL"].sort_values("Date")

print(
    aapl[
        ["Date", "Ticker", "Adj Close", "Target"]
    ].tail(6).to_string(index=False)
)

print("\nMissing Target Values:")
print(df["Target"].isna().sum())


# Verify next-day target alignment
print("\nChecking calculated next-day targets:")

check_df = df.sort_values(["Ticker", "Date"]).copy()

check_df["Calculated_Target"] = (
    check_df["Next_Close"] > check_df["Adj Close"]
).astype(int)

# Only compare rows with an available next-day price
valid_rows = check_df["Next_Close"].notna()

mismatches = (
    check_df.loc[valid_rows, "Target"]
    != check_df.loc[valid_rows, "Calculated_Target"]
).sum()

print("Target mismatches:", mismatches)

print(
    "\nRows without a next-day closing price:",
    (~valid_rows).sum()
)

print("\nStocks included in the dataset:")
print(df["Ticker"].unique())

print("\nTotal number of stocks:")
print(df["Ticker"].nunique())

print("\nObservations per stock:")
print(df.groupby("Ticker").size())

print("\nPredictions per stock:")
print(pd.concat(all_predictions).groupby("Ticker").size())

print("\nFinal observations for all stocks:")

print(
    check_df.groupby("Ticker").tail(3)[
        ["Date", "Ticker", "Adj Close",
         "Next_Close", "Target", "Calculated_Target"]
    ].to_string(index=False)
)