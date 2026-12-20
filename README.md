# Stock Movement Prediction Using Transformers

## Project Overview

This project is an undergraduate computer science independent study focused on applying machine learning and deep learning techniques to financial time-series data.

The objective is to investigate how different predictive models perform across changing market conditions while implementing a walk-forward evaluation framework designed to prevent data leakage.

## Research Question

How does the predictive and economic performance of Transformer-based stock movement prediction change across market regimes under leakage-free walk-forward evaluation?

## Models

This research compares three machine learning architectures:

- **Logistic Regression:** Traditional machine learning baseline.
- **Long Short-Term Memory (LSTM):** Recurrent neural network designed to capture temporal dependencies.
- **Transformer:** Attention-based deep learning architecture designed to identify relationships within sequential financial data.

## Dataset

- 20 publicly traded stocks
- Historical data from March 2005 through December 2025
- 100,245 valid labeled observations
- 99,665 time-series sequences
- 12 input features
- 30-day historical sequence windows
- S&P 500 and VIX market data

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

### Market Regime Analysis

Model performance will be evaluated under different market conditions, including:

- Bull markets
- Bear markets
- High-volatility environments
- Low-volatility environments

### Evaluation Metrics

Planned predictive performance metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Planned economic performance metrics include:

- Strategy returns
- Sharpe ratio
- Maximum drawdown
- Portfolio turnover

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Matplotlib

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

## Running the Project

Run the prepare sequence to see the different sequences of the model
Run the feature engineering program to start to see how the model functions

```bash
python3 prepare_sequences.py
```
```bash
python3 feature_engineering.py
```
## Project Status

Currently in development as an undergraduate independent research study at Bridgewater State University.

## Disclaimer

This project is intended for academic and research purposes only and is not intended to provide financial or investment advice.
