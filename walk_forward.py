import pandas as pd
import numpy as np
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


# Walk-forward configuration
START_TEST_YEAR = 2015
END_TEST_YEAR = 2025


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

print("\nFinal AAPL observations:")
print(
    check_df[check_df["Ticker"] == "AAPL"][
        ["Date", "Adj Close", "Next_Close",
         "Target", "Calculated_Target"]
    ].tail(3).to_string(index=False)
)
