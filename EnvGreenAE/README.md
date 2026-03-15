# EnvGreenAE - Greenhouse Anomaly Detection

A time series anomaly detection framework based on a Transformer + TCN hybrid architecture.

## Features

- **EnvGreenAE Model**: Autoencoder with Transformer encoder and TCN decoder
- **Greenhouse Dataset**: Preprocessed greenhouse environmental monitoring data
- **Universal Data Converter**: Supports multiple data formats and preprocessing strategies
- **Complete Training Pipeline**: Includes noise injection, model training, evaluation, and visualization

## Quick Start

### Installation

```bash
pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python scripts/train.py --epochs 15 --plot_dir result/plots
```

Arguments:
- `--window_len`: Sliding window length (default: 64)
- `--batch_size`: Training batch size (default: 512)
- `--hidden_dim`: Hidden layer dimension (default: 32)
- `--epochs`: Number of training epochs (default: 100)
- `--lr`: Learning rate (default: 0.001)
- `--threshold`: Anomaly threshold (default: 0.12)
- `--plot_dir`: Directory to save visualization plots

## Project Structure

```
EnvGreenAE/
├── src/
│   ├── models/
│   │   ├── layers.py          # TCN, Attention, PositionalEncoding
│   │   └── env_green_ae.py    # EnvGreenAE core model
│   ├── data/
│   │   ├── converter.py       # Universal data format converter
│   │   ├── dataset.py         # Greenhouse data loading interface
│   │   └── greenhouse_data/   # Preprocessed data (.npy)
│   └── utils/
│       ├── metrics.py         # Anomaly scores, thresholds, evaluation
│       ├── predict.py         # Batch inference
│       └── visualization.py   # Result visualization
└── scripts/
    └── train.py               # Training entry script
```

## Model Architecture

**EnvGreenAE** adopts an encoder-decoder structure:

- **Encoder**: Transformer Encoder (multi-head self-attention)
- **Decoder**: TCN (Temporal Convolutional Network) with multi-scale dilated convolutions
- **Key components**: Positional encoding, residual connections, weight normalization

## Training Strategy

- **Noise injection**: Dynamic Gaussian noise injected over random intervals during training (3x amplification)
- **Optimizer**: Adam
- **Loss function**: MSE (Mean Squared Error)

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score

## Visualization

After training, comparison plots are automatically generated for each feature dimension:
- Ground truth vs. predicted values
- Anomaly score curves
- Ground truth labels vs. predicted labels
