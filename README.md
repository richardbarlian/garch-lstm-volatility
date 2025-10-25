# GARCH-LSTM: Volatility Forecasting

> A hybrid approach combining traditional econometric models with deep learning for financial volatility forecasting

> This framework integrates GARCH models for capturing conditional heteroskedasticity with LSTM networks for learning complex temporal patterns in financial time series

## Overview

The system implements a rigorous methodology for volatility prediction that combines:

- **GARCH models** for capturing volatility clustering and persistence
- **LSTM networks** for learning non-linear temporal dependencies
- **Monte Carlo Permutation testing** for model validation and significance testing
- **Multiple technical indicators** for comprehensive feature representation

## Installation

```bash
python -m venv <virtual_env>
pip install -r requirements.txt
source <virtual_env>/bin/activate  # Linux/Mac
```

## Usage Pipeline

### 1. Data Processing

```bash
python process_dataset.py
```

Downloads and processes stock data (1990–2020) across multiple sectors, calculating:

- Technical indicators (RSI, SMA, EMA, MACD)
- Rolling volatility measures
- GARCH volatility predictions
- Statistical features (skewness, kurtosis, Hurst exponent)

### 2. Data Exploration

```bash
python explore_dataset.py
```

Analyzes processed datasets for quality assurance and feature distribution analysis.

### 3. Model Training

```bash
python train.py
```

Trains probabilistic LSTM models with early stopping and calibration monitoring. Training output shows progressive improvement in negative log-likelihood loss:

```
Epoch 54 | Train: -0.3835 | Test: -0.5057 (1)
Epoch 55 | Train: -0.3885 | Test: -0.4954 (2)
...
Early stopping at epoch 116
Calibration on test set:
  1σ: 0.700 (expected ~0.683)
  2σ: 0.925 (expected ~0.955)
  Mean absolute error: 0.000783
```

### 4. Model Validation

```bash
python test.py
```

Comprehensive testing framework implementing Aronson’s Monte Carlo Permutation test:

```
Testing: AAPL
  Real test MAE: 0.001155
  MCP results:
    Permutation: p-value: 0.0000 [significant]
    Brownian: p-value: 0.0000 [significant]
  Feature importance:
    Log_Returns: 2.257 [critical]
    GARCH_Rolling_Predictions: 1.802 [critical]
```

---

## Methodology

### Evidence-Based Testing Philosophy

Traditional technical analysis often relies on anecdotal backtests and pattern recognition prone to data snooping and overfitting.
This project adopts the principles of **Evidence-Based Technical Analysis (EBTA)**, as proposed by _David Aronson_, reframing trading research as a _scientific inquiry_.

Key principles include:

1. **Null Hypothesis Discipline**
   Every strategy or model is tested against the null hypothesis:
   _“This pattern or prediction is no better than random.”_

2. **Out-of-Sample Falsification**
   Results must systematically reject the null across multiple validation regimes (permutation, Brownian surrogates, rolling windows) to be considered statistically meaningful.

3. **Multiple Hypothesis Control**
   Each feature or indicator is tested for statistical independence and predictive contribution through permutation-based feature importance.

This ensures that any discovered “edge” is **statistically defensible**, not a byproduct of curve-fitting or data mining.

---

### Feature Engineering

- **Log Returns**: Primary return series
- **GARCH Predictions**: Rolling 1-step volatility forecasts
- **Technical Indicators**: RSI, MACD, moving averages
- **Statistical Moments**: Rolling skewness and kurtosis
- **Market Microstructure**: Trading range, volume changes
- **Long Memory**: Hurst exponent for persistence measurement

### Model Architecture

- **Probabilistic LSTM** with Gaussian mixture outputs
- **Multi-timeframe analysis** (N=30 lag steps, T=4 sequence length)
- **Dropout regularization** (p=0.5) for robust generalization
- **Early stopping** based on validation loss with patience=10

---

### Validation Framework

This framework operationalizes _EBTA-style falsification_ through a multi-layered validation protocol designed to rigorously test model robustness and statistical legitimacy.

| Test Type                        | Purpose                     | Description                                                                                                                                                                                               |
| -------------------------------- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Monte Carlo Permutation Test** | Null hypothesis rejection   | Shuffles target-volatility sequences to simulate the absence of predictive structure. The model’s observed MAE is compared against a null distribution of 1000 random permutations to compute p-values.   |
| **Brownian Surrogate Test**      | Temporal dependence control | Replaces real data with Brownian motion surrogates that preserve distributional characteristics but destroy serial correlation, testing whether model performance arises from temporal patterns or noise. |
| **Rolling Window Significance**  | Temporal stability          | Evaluates whether model significance persists over time by applying permutation testing on successive sub-windows.                                                                                        |
| **Feature Shuffle Importance**   | Predictor validation        | Randomizes each feature independently to quantify its contribution to predictive accuracy. Features with high degradation scores are classified as critical predictors.                                   |

## Results

The framework demonstrates strong predictive performance across multiple stocks:

```
Significant results (p < 0.05):
  Permutation: 6/8 stocks
  Brownian: 5/8 stocks
```

Key findings:

- **Log Returns** and **GARCH predictions** consistently identified as most critical features
- **Strong temporal stability** with rolling window significance >90% for most stocks
- **Robust out-of-sample performance** with MAE ranging 0.0007–0.0078
- **Effective calibration** with σ/MAE ratios near optimal 1.0–2.0 range

## Technical Implementation

### Data Sources

- Yahoo Finance API for historical price data
- 30-year period (1990–2020) for robust estimation
- Multi-sector coverage (Technology, Finance, Healthcare, Energy, Consumer)

### Statistical Testing

- **Null Hypothesis**: Model performance indistinguishable from random
- **Alternative**: Model captures genuine predictive patterns
- **Significance Level**: α = 0.05 for both permutation and Brownian tests

---

## Output Files

- `dataset/processed/`: Processed stock data with engineered features
- `checkpoints/<ticker>/`: Trained model weights and training history
- `test_images/<ticker>/`: Diagnostic plots and validation results

---

## Requirements

See `requirements.txt` for the complete dependency list. Key packages include:

- **PyTorch** — deep learning implementation
- **arch** — GARCH modeling
- **scikit-learn** — preprocessing and metrics
- **yfinance** — data acquisition
