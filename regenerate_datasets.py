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
