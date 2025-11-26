# Advanced Time Series Forecasting with Attention-Based Neural Networks

This project implements a complete pipeline for multivariate time-series forecasting using an Encoder-Decoder LSTM with a simple additive attention mechanism (PyTorch). The repository also contains a baseline standard LSTM model for comparison, synthetic data generation code, training & evaluation scripts, and an analysis markdown summarizing results and attention interpretation.

## Structure
- `data.py` - synthetic multivariate dataset generator and train/val/test split loader
- `models.py` - Encoder-Decoder with Attention and Baseline LSTM models
- `train.py` - training loop, hyperparameter options, logging, checkpoint saving
- `evaluate.py` - evaluation on test set and metric reporting (MAE, RMSE, directional accuracy)
- `analysis.md` - textual analysis and interpretation of attention weights
- `requirements.txt` - Python package requirements
- `example_notebook.ipynb` - (small) to demonstrate usage interactively

## How to run (example)
1. Create a virtual environment, install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the attention model (example):
   ```bash
   python train.py --model attention --epochs 10 --save_dir checkpoints/att
   ```
3. Train baseline:
   ```bash
   python train.py --model baseline --epochs 10 --save_dir checkpoints/base
   ```
4. Evaluate:
   ```bash
   python evaluate.py --checkpoint checkpoints/att/best.pth --model attention
   ```

## Deliverables
- Complete, runnable Python source for the pipeline.
- A text-based analysis file (`analysis.md`) that compares metrics and interprets attention weights.
- Saved checkpoints (if you run training locally you will get them).
