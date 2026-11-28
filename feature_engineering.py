
import pandas as pd

# Step 1: Load the dataset
df = pd.read_csv("stock_transformer_dataset (1).csv")

# Step 2: Convert dates into datetime format
df["Date"] = pd.to_datetime(df["Date"])

# Step 3: Sort stocks chronologically
df = df.sort_values(["Ticker", "Date"])

# Step 4: Explore the dataset
print("First five rows:")
print(df.head())

print("\nDataset dimensions:")
print(df.shape)

print("\nNumber of stocks:")
print(df["Ticker"].nunique())

print("\nDate range:")
print(df["Date"].min(), "to", df["Date"].max())

print("\nMissing values:")
print(df.isnull().sum())


# Calculate daily returns for each stock
df["Daily_Return"] = (
    df.groupby("Ticker")["Adj Close"]
    .pct_change(fill_method=None)
)

# Display the results for all stocks
print("\nDaily Returns for All Stocks:")
print(df[["Date", "Ticker", "Daily_Return"]].groupby("Ticker").head(3))


# Calculate  volatility for each stock
for window in [5, 10, 20]:
    df[f"Volatility_{window}"] = (
        df.groupby("Ticker")["Daily_Return"]
        .transform(lambda x: x.rolling(window).std())
    )

# Display the results for all stocks
print("\nVolatility for All Stocks:")
print(
    df.groupby("Ticker")[[
        "Date",
        "Ticker",
        "Volatility_5",
        "Volatility_10",
        "Volatility_20"
    ]].tail(3).to_string(index=False)
)


# Calculate moving averages for all stocks
for window in [5, 20, 50]:
    df[f"SMA_{window}"] = (
        df.groupby("Ticker")["Adj Close"]
        .transform(lambda x: x.rolling(window).mean())
    )

    # Calculate relative distance from moving average
    df[f"SMA_Relative_{window}"] = (
        df["Adj Close"] / df[f"SMA_{window}"] - 1
    )

# Display latest moving averages for all stocks
print("\nMoving Averages for All Stocks:")

print(
    df.groupby("Ticker")[[
        "Date",
        "Ticker",
        "SMA_5",
        "SMA_20",
        "SMA_50",
        "SMA_Relative_20"
    ]].tail(3).to_string(index=False)
)


# Calculate 14-day RSI for each stock
def calculate_rsi(prices, window=14):
    delta = prices.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(window).mean()
    avg_loss = losses.rolling(window).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    # Handle periods with zero average losses or gains
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)

    return rsi

df["RSI_14"] = (
    df.groupby("Ticker")["Adj Close"]
    .transform(calculate_rsi)
)

# Display latest RSI values for all stocks
print("\nRSI for All Stocks:")

print(
    df.groupby("Ticker")[[
        "Date",
        "Ticker",
        "RSI_14"
    ]].tail(3).to_string(index=False)
)


# Calculate MACD for each stock
def calculate_macd(prices):
    ema_12 = prices.ewm(
        span=12, adjust=False, min_periods=12
    ).mean()

    ema_26 = prices.ewm(
        span=26, adjust=False, min_periods=26
    ).mean()

    macd_line = ema_12 - ema_26

    signal_line = macd_line.ewm(
        span=9, adjust=False, min_periods=9
    ).mean()

    histogram = macd_line - signal_line

    return pd.DataFrame({
        "MACD": macd_line,
        "MACD_Signal": signal_line,
        "MACD_Histogram": histogram
    }, index=prices.index)


# Calculate MACD separately for each stock
macd_results = []

for ticker, group in df.groupby("Ticker"):
    macd = calculate_macd(group["Adj Close"])
    macd_results.append(macd)

macd_df = pd.concat(macd_results).sort_index()

df[["MACD", "MACD_Signal", "MACD_Histogram"]] = macd_df

# Display the latest MACD results
print("\nMACD for All Stocks:")

print(
    df.groupby("Ticker")[[
        "Date",
        "Ticker",
        "MACD",
        "MACD_Signal",
        "MACD_Histogram"
    ]].tail(3).to_string(index=False)
)


# Calculate 20-day average trading volume
df["Volume_MA_20"] = (
    df.groupby("Ticker")["Volume"]
    .transform(lambda x: x.rolling(20).mean())
)

# Calculate relative volume
df["Relative_Volume"] = (
    df["Volume"] / df["Volume_MA_20"]
)

# Display latest volume features for all stocks
print("\nVolume Features for All Stocks:")

print(
    df.groupby("Ticker")[[
        "Date",
        "Ticker",
        "Volume",
        "Volume_MA_20",
        "Relative_Volume"
    ]].tail(3).to_string(index=False)
)



# Calculate the following trading day's return
df["Next_Day_Return"] = (
    df.groupby("Ticker")["Daily_Return"].shift(-1)
)

# Remove rows without a known next-day return
df = df.dropna(
    subset=["Next_Day_Return"]
).copy()

# Create the prediction label
df["Target"] = (
    df["Next_Day_Return"] > 0
).astype("Int64")

print("Rows after removing unknown targets:", len(df))

# Display the last five observations for Apple
print("\nNext-Day Prediction Target:")

print(
    df[df["Ticker"] == "AAPL"][[
        "Date",
        "Daily_Return",
        "Next_Day_Return",
        "Target"
    ]].tail(5).to_string(index=False)
)


import numpy as np

# Select the features we'll use for prediction
feature_columns = [
    "Daily_Return",
    "Volatility_5",
    "Volatility_10",
    "Volatility_20",
    "SMA_Relative_5",
    "SMA_Relative_20",
    "SMA_Relative_50",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "Relative_Volume"
]

# Check missing feature values
print("\nMissing Feature Values:")
print(df[feature_columns].isna().sum())

# Check infinite feature values
print("\nInfinite Feature Values:")
print(
    np.isinf(
        df[feature_columns].to_numpy(dtype=float)
    ).sum()
)

# Check missing prediction labels
print("\nMissing Targets:")
print(df["Target"].isna().sum())


# Create a clean copy for machine learning
model_df = df.copy()

# Replace infinite values with missing values
model_df[feature_columns] = (
    model_df[feature_columns]
    .replace([np.inf, -np.inf], np.nan)
)

# Remove rows without complete features or targets
model_df = model_df.dropna(
    subset=feature_columns + ["Target", "Next_Day_Return"]
).copy()

# Sort the cleaned data
model_df = model_df.sort_values(
    ["Ticker", "Date"]
).reset_index(drop=True)

# Check the cleaned dataset
print("\nCleaned Dataset Shape:")
print(model_df.shape)

print("\nRemaining Stocks:")
print(model_df["Ticker"].nunique())

print("\nDate Range:")
print(model_df["Date"].min(), "to", model_df["Date"].max())

print("\nRemaining Missing Feature Values:")
print(model_df[feature_columns].isna().sum())

# Save the cleaned dataset
model_df.to_csv(
    "stock_features_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")

