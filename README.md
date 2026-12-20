# Stock Movement Prediction Using Transformers

## Project Overview

This project is an undergraduate computer science independent study focused on applying machine learning and deep learning techniques to financial time-series data.

The objective is to investigate how different predictive models perform across changing market conditions while implementing a walk-forward evaluation framework designed to prevent data leakage.

## Research Question

How does the predictive and economic performance of Transformer-based stock movement prediction change across market regimes under leakage-free walk-forward evaluation?

## Getting Started

### Prerequisites

- Python 3
- Git
- Access to the original historical stock market dataset

### Installation

Clone this repository and navigate to the project directory.

Install the required Python libraries:

`pip install -r requirements.txt`

Place the required dataset files in the project directory before executing the Python scripts.

Follow the execution order below to reproduce the research experiments.
## Execution Order

1. Run `feature_engineering.py` to preprocess the dataset.
2. Run `prepare_sequences.py` to construct sequences and train the initial Transformer model.
3. Run `logistic_baseline.py` to train the baseline model.
4. Run `train_lstm.py` to train the LSTM model.
5. Run `evaluate_all_models.py` to compare model performance.
6. Run `walk_forward.py` to conduct historical out-of-sample evaluation.
7. Run `market_regime_analysis.py` to evaluate performance across market regimes.
8. Run `export_results.py` to generate the Excel results workbook.


## Models

This research compares three machine learning architectures:

- **Logistic Regression:** Traditional machine learning baseline.
- **Long Short-Term Memory (LSTM):** Recurrent neural network designed to capture temporal dependencies.
- **Transformer:** Attention-based deep learning architecture designed to identify relationships within sequential financial data.

Dataset Availability

The cleaned and feature-engineered dataset is available directly within this repository:

stock_features_cleaned.csv

The dataset is approximately 47 MB and contains the historical financial data and technical indicators required for model training and evaluation.

The original dataset was sourced from Kaggle and is not included in this repository. However, feature_engineering.py is provided to demonstrate the data preprocessing and feature engineering methodology.

Users working with the provided cleaned dataset can skip the initial feature engineering step and begin by running prepare_sequences.py.
The prediction target is binary, representing whether a stock's closing price increases or does not increase on the following trading day.

## Feature Engineering

The project incorporates several financial and technical indicators:

- Daily returns
- Rolling volatility (5, 10, and 20 days)
- Relative simple moving averages (5, 20, and 50 days)
- Relative Strength Index (RSI)
- Normalized MACD indicators
- Relative trading volume

## Research Methodology

### Walk-Forward Evaluation

An expanding-window approach is implemented to simulate chronological model training and evaluation.

- 11 annual testing folds from 2015 through 2025
- Expanding historical training datasets
- One-year validation periods
- One-year testing periods
- Training-only feature standardization
- Boundary-date removal to prevent next-day label leakage
- Target alignment and sequence continuity verification

Market Regime Analysis
Model performance was evaluated under two market conditions using the 126-trading-day return of the S&P 500 Index:
- Bull markets: Positive 126-day market return.
- Bear markets: Zero or negative 126-day market return.
Each model was evaluated across 55,280 out-of-sample observations:
- 42,460 bullish market observations (76.81%)
- 12,820 bearish market observations (23.19%)
This analysis examines whether predictive performance changes across market conditions.

Evaluation Metrics

The following classification metrics were used to evaluate predictive performance:

Accuracy
Precision
Recall
F1-score
Balanced accuracy
ROC-AUC

A majority-class baseline was also included in the initial model comparison to determine whether the trained models provided an improvement over a simple classification strategy
## Project Structure

| File | Description |
|---|---|
| `feature_engineering.py` | Preprocesses historical stock market data and calculates technical indicators. |
| `prepare_sequences.py` | Constructs 30-day sequences, classifies market regimes, standardizes features, splits the dataset, and trains the initial Transformer model. |
| `logistic_baseline.py` | Trains and evaluates the Logistic Regression baseline model. |
| `stock_lstm.py` | Defines the Long Short-Term Memory (LSTM) model architecture. |
| `stock_transformer.py` | Defines the Transformer model architecture using self-attention and positional embeddings. |
| `train_lstm.py` | Handles LSTM model training and validation. |
| `evaluate_all_models.py` | Evaluates and compares the three models against a majority-class baseline. |
| `walk_forward.py` | Conducts expanding-window walk-forward evaluation from 2015 to 2025 and exports predictions and performance metrics. |
| `market_regime_analysis.py` | Compares model performance under bullish and bearish market conditions. |
| `export_results.py` | Exports research findings and performance metrics into an Excel workbook. |

## Technologies and Libraries

- Python
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- OpenPyXL

## Key Research Findings

- Completed 33 model-year evaluations across 11 annual walk-forward testing periods.
- Evaluated 165,840 model predictions across bullish and bearish market conditions.
- Logistic Regression achieved the highest ROC-AUC during bullish market conditions (0.5115).
- LSTM achieved the highest ROC-AUC during bearish market conditions (0.5134).
- The Transformer achieved the highest classification accuracy during bearish market conditions (52.79%).
- All three models demonstrated limited predictive discrimination, with ROC-AUC and balanced accuracy scores generally remaining close to 0.50.
- Increased model complexity did not consistently lead to improved predictive performance.

### Market Regime Results

| Model | Market Regime | Accuracy | Balanced Accuracy | ROC-AUC |
|---|---|---:|---:|---:|
| Logistic Regression | Bull | 52.41% | 50.49% | 0.5115 |
| Logistic Regression | Bear | 52.75% | 50.81% | 0.5083 |
| LSTM | Bull | 52.11% | 50.44% | 0.5103 |
| LSTM | Bear | 52.64% | 50.84% | 0.5134 |
| Transformer | Bull | 52.14% | 50.30% | 0.5075 |
| Transformer | Bear | 52.79% | 50.84% | 0.4986 |





## Future Work

- Economic performance evaluation through backtesting.
- Transaction cost analysis and risk-adjusted performance metrics.
- Interactive dashboard for non-technical audiences.
- Exploration of alternative market regime classifications and model configurations.
## Current Progress

- [x] Historical data collection
- [x] Data cleaning and preprocessing
- [x] Technical indicator feature engineering
- [x] Binary target generation and verification
- [x] Time-series sequence construction
- [x] Expanding-window walk-forward implementation
- [x] Training-only feature standardization
- [x] Numerical data-quality verification
- [x] Walk-forward model training and evaluation
- [x] Market regime performance comparison
- [ ] Economic performance evaluation
- [ ] Final research analysis


## Project Status

Currently in development as an undergraduate independent research study at Bridgewater State University.

## Disclaimer

This project is intended for academic and research purposes only and is not intended to provide financial or investment advice.
