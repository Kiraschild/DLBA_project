# Pruning and Trust Metrics Evaluation

This project evaluates how different pruning methods (magnitude L1/L2, movement, structured) affect model trust-related metrics including calibration, out-of-distribution (OOD) detection, and robustness, while maintaining similar accuracy.

## Project Overview

- **Research Question**: Do common pruning methods help or hurt calibration, OOD detection, and robustness when top-line accuracy is roughly fixed?
- **Models**: ResNet and small Vision Transformer
- **Datasets**: CIFAR-10, CIFAR-100, ImageNet
- **Pruning Methods**: Magnitude (L1/L2), Movement, Structured
- **Evaluation Metrics**:
  - ECE (Expected Calibration Error) for calibration
  - AUROC for OOD detection
  - Robustness (FGSM/PGD attacks)

## Installation

1. Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start: Run All Experiments

To run all experiments (baseline + all pruning methods):

```bash
python run_experiments.py
```

This will:

1. Train models with different pruning methods
2. Evaluate each on calibration, OOD detection, and robustness
3. Generate a summary CSV with all results

### Training a Single Model

Train a baseline ResNet on CIFAR-10:

```bash
python train.py --model resnet --dataset cifar10 --pruning_method none --epochs 100
```

Train with magnitude L1 pruning:

```bash
python train.py --model resnet --dataset cifar10 --pruning_method magnitude_l1 --pruning_ratio 0.5 --epochs 100
```

Train a transformer:

```bash
python train.py --model transformer --dataset cifar10 --pruning_method movement --pruning_ratio 0.5 --epochs 100
```

### Evaluating a Model

Evaluate a trained model:

```bash
python evaluate.py --model resnet --dataset cifar10 --experiment_name resnet_cifar10_magnitude_l1_p0.5 --eval_ood --eval_robustness
```

### Command Line Arguments

Key arguments for `train.py`:

- `--model`: Model architecture (`resnet` or `transformer`)
- `--dataset`: Dataset (`cifar10`, `cifar100`, `imagenet`)
- `--pruning_method`: Pruning method (`none`, `magnitude_l1`, `magnitude_l2`, `movement`, `structured`)
- `--pruning_ratio`: Target pruning ratio (0-1, default: 0.5)
- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size (default: 128)
- `--lr`: Learning rate (default: 0.1)
- `--experiment_name`: Name for saving results/checkpoints

Key arguments for `evaluate.py`:

- `--eval_ood`: Enable OOD detection evaluation
- `--eval_robustness`: Enable robustness evaluation
- `--fgsm_eps`: Epsilon for FGSM attack (default: 0.03)
- `--pgd_eps`: Epsilon for PGD attack (default: 0.03)
- `--pgd_steps`: Number of PGD steps (default: 10)

See `config.py` for all available options.

## Project Structure

```
.
├── config.py                  # Configuration and argument parsing
├── train.py                   # Training script
├── evaluate.py                # Evaluation script
├── run_experiments.py         # Run all experiments
├── requirements.txt           # Python dependencies
├── models/
│   ├── resnet.py             # ResNet implementation
│   └── transformer.py        # Vision Transformer implementation
├── pruning/
│   └── methods.py            # Pruning methods (magnitude, movement, structured)
├── evaluation/
│   └── metrics.py            # Evaluation metrics (ECE, AUROC, robustness)
└── utils/
    └── data_loader.py        # Data loading utilities
```

## Pruning Methods

1. **Magnitude Pruning (L1/L2)**: Prunes weights with smallest L1 or L2 norm
2. **Movement Pruning**: Tracks importance via gradient movements during training
3. **Structured Pruning**: Prunes entire channels/filters

## Evaluation Metrics

1. **ECE (Expected Calibration Error)**: Measures how well predicted probabilities match actual accuracy
2. **AUROC (OOD Detection)**: Measures ability to distinguish in-distribution from out-of-distribution samples
3. **Robustness**: Measures accuracy under FGSM and PGD adversarial attacks

## Results

Results are saved in:

- Checkpoints: `./checkpoints/{experiment_name}_best.pth`
- Results JSON: `./results/{experiment_name}_results.json`
- Summary CSV: `./results/summary.csv`

## Example Experiments

The project includes experiments comparing:

- Baseline (no pruning) vs. pruned models
- Different pruning methods at same sparsity
- Models matched on accuracy to see trade-offs in trust metrics

## Notes

- For ImageNet, you'll need to download and organize the dataset separately
- Training can take several hours depending on hardware and dataset
- Results may vary due to random initialization - consider running multiple seeds for statistical significance

## Citation

This project is part of a DLBA course project exploring the relationship between pruning and model trustworthiness.
