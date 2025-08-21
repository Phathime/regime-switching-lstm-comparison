# regime-switching-lstm-comparison
## Overview
Comparative analysis of three advanced time series models for financial return prediction: Markov-Switching (MSW), Self-Exciting Threshold Autoregressive (STAR), and Long Short-Term Memory (LSTM) neural networks. This study evaluates their effectiveness in capturing non-linear patterns in Microsoft stock returns.

## Models Implemented

### 1. Markov-Switching Model (MSW)
- Captures regime changes between calm and volatile market periods
- Two-state model with regime-dependent parameters
- Rolling forecast implementation to address out-of-sample limitations

### 2. Self-Exciting TAR (STAR)
- Smooth transition between regimes
- Designed for gradual market shifts
- Note: Encountered convergence issues in out-of-sample forecasting

### 3. Long Short-Term Memory (LSTM)
- Deep learning approach with 2 LSTM layers (50 units each)
- Enhanced with technical indicators
- Dropout regularization to prevent overfitting

## Data & Features
- **Primary Data**: Microsoft daily stock prices from WRDS
- **Target Variable**: Log returns
- **Additional Features for LSTM**:
  - RSI (Relative Strength Index)
  - SMA (Simple Moving Average)
  - MACD and Signal
  - 20-day rolling volatility
  - ATR (Average True Range)

## Results Summary

| Model | In-Sample MSE | In-Sample MAE | Out-Sample MSE | Out-Sample MAE |
|-------|---------------|---------------|----------------|----------------|
| LSTM | 0.0011 | 0.0187 | 0.0005 | 0.0180 |
| MSW | 0.0009 | 0.0159 | 0.0003 | 0.0123 |
| STAR | 0.0010 | 0.0165 | 0.0003 | 0.0121 |

### Key Findings
- **MSW performs best overall** with lowest error metrics
- LSTM shows good performance but slightly higher errors
- STAR model faces implementation challenges for out-of-sample forecasting

## Technical Details

### MSW Implementation
```python
# Two regimes identified:
# Regime 0: Low volatility (σ² = 0.0003)
# Regime 1: High volatility (σ² = 0.0137)
# Persistence: 98% for calm periods, 59% for volatile periods
```
### LSTM Architecture
```python
Layer (type)                 Output Shape              Param #   
=================================================================
lstm (LSTM)                  (None, 60, 50)            11,800    
dropout (Dropout)            (None, 60, 50)            0         
lstm_1 (LSTM)                (None, 50)                20,200    
dropout_1 (Dropout)          (None, 50)                0         
dense (Dense)                (None, 1)                 51        
=================================================================
Total params: 32,051
```

## Implementation Challenges & Solutions
### Challenge 1: MSW Out-of-Sample Forecasting

Issue: Constant predictions for standard forecast
Solution: Implemented rolling one-step-ahead forecast
Result: Improved forecast accuracy and realistic trajectories

### Challenge 2: STAR Model Convergence

Issue: Out-of-sample predictions remain flat
Attempted Solutions: Various optimization routines
Status: Documented as known limitation

### Challenge 3: LSTM Overfitting

Issue: Potential overfitting to training data
Solution: Dropout layers (0.2) and early stopping
Result: Stable validation loss

## Conclusions

Regime-switching models excel at capturing market dynamics
LSTM provides competitive performance with proper regularization
Model selection depends on specific use case and interpretability needs
Transparency about limitations enhances research credibility

Author
Sita-Fatime Dosso
Master of Financial Economics, Western University
LinkedIn | sdosso@uwo.ca

This research demonstrates practical implementation challenges in financial time series modeling, with honest documentation of both successes and limitations.
