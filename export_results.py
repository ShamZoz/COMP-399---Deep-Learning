
import pandas as pd

# Dataset summary
summary = pd.DataFrame({
    "Category": [
        "Number of Stocks",
        "Start Date",
        "End Date",
        "Total Records",
        "Total Sequences",
        "Number of Features",
        "Sequence Length"
    ],
    "Value": [
        20,
        "2005-03-15",
        "2025-12-30",
        100265,
        99685,
        12,
        30
    ]
})

# Model features
features = pd.DataFrame({
    "Features": [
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
})

# Dataset splits
splits = pd.DataFrame({
    "Dataset": ["Training", "Validation", "Testing"],
    "Sequences": [68425, 15600, 15620],
    "Sequence Length": [30, 30, 30],
    "Features": [12, 12, 12]
})

# Preliminary model performance
performance = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "LSTM",
        "Transformer",
        "Majority Baseline"
    ],
    "Accuracy (%)": [52.93, 52.66, 53.10, 53.78],
    "Precision (%)": [53.77, 53.82, 53.82, 53.78],
    "Recall (%)": [88.88, 84.29, 90.01, 100.00],
    "F1 Score (%)": [67.00, 65.69, 67.36, 69.94]
})

# Market regimes
regimes = pd.read_csv("market_regime_results.csv")

# Future walk-forward results
walk_forward = pd.read_csv("walk_forward_results.csv")

# Future economic results
economic = pd.DataFrame(columns=[
    "Year", "Model", "Total Return",
    "Sharpe Ratio", "Maximum Drawdown"
])

# Export everything into one Excel workbook
with pd.ExcelWriter(
    "Stock_Transformer_Results.xlsx",
    engine="openpyxl"
) as writer:

    summary.to_excel(writer, sheet_name="Dataset Summary", index=False)
    features.to_excel(writer, sheet_name="Model Features", index=False)
    splits.to_excel(writer, sheet_name="Dataset Splits", index=False)
    performance.to_excel(writer, sheet_name="Model Performance", index=False)
    regimes.to_excel(writer, sheet_name="Market Regimes", index=False)
    walk_forward.to_excel(writer, sheet_name="Walk-Forward Results", index=False)
    economic.to_excel(writer, sheet_name="Economic Performance", index=False)

print("Excel workbook created successfully!")
