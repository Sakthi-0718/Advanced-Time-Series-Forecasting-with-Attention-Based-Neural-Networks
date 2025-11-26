# Analysis of Results and Attention Interpretation

This document explains how to interpret the results and attention weights extracted from the trained attention model.

## Metrics
We report MAE and RMSE on the held-out test set and compare against a baseline LSTM. Typical expectations on this synthetic dataset:
- Attention model often better captures long-range dependencies (seasonality, structural breaks)
- Baseline LSTM may be competitive for short horizons but worse at capturing distant dependencies

## Attention inspection
After evaluation, the `evaluate.py` prints the attention weights for the first test batch. Each row corresponds to the attention distribution over encoder time steps for a target time step. Inspect which encoder time steps received highest weights. If the model puts high weight on earlier seasonal peaks, that indicates it learned long-range seasonality.

## Recommendations
- Run a hyperparameter sweep on embedding/hidden size, encoder length, and attention variants.
- Try multi-head attention (Transformer) for improved capacity.
- Use real financial datasets (Yahoo Finance) for production evaluation and properly handle non-stationarity via differencing or time-based cross-validation.
