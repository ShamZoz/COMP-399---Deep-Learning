import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)

df = pd.read_csv(
    "stock_features_cleaned.csv",
    parse_dates=["Date"]
)

market = (
    df[["Date", "SP500_Close"]]
    .drop_duplicates(subset=["Date"])
    .sort_values("Date")
    .copy()
)

market["SP500_Return_126"] = (
    market["SP500_Close"].pct_change(
        periods=126, fill_method=None
    )
)

market["Market_Regime"] = np.where(
    market["SP500_Return_126"] > 0,
    "Bull",
    "Bear"
)

market.loc[
    market["SP500_Return_126"].isna(),
    "Market_Regime"
] = "Unknown"

predictions = pd.read_csv(
    "walk_forward_predictions.csv",
    parse_dates=["Date"]
)

predictions = predictions.merge(
    market[["Date", "Market_Regime"]],
    on="Date",
    how="left",
    validate="many_to_one"
)

print(predictions.head())

print(predictions["Market_Regime"].value_counts())

results = []

valid_predictions = predictions[
    predictions["Market_Regime"].isin(["Bull", "Bear"])
]

for (model, regime), group in valid_predictions.groupby(
    ["Model", "Market_Regime"]
):

    actual = group["Actual"]
    predicted = group["Prediction"]
    probability = group["Probability"]

    results.append({
        "Model": model,
        "Market Regime": regime,
        "Samples": len(group),
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            actual, predicted
        ),
        "ROC-AUC": (
            roc_auc_score(actual, probability)
            if actual.nunique() > 1 else np.nan
        )
    })

regime_results = pd.DataFrame(results)

print(regime_results.round(4))

regime_results.to_csv(
    "market_regime_results.csv",
    index=False
)

print("Market regime analysis completed!")