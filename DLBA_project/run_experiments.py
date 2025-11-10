"""
Run all experiments: baseline and different pruning methods.
"""
import os
import subprocess
import json
import pandas as pd
from config import get_config


def run_experiment(model_name, dataset, pruning_method, pruning_ratio=0.5, epochs=100):
    """Run a single experiment"""
    experiment_name = f"{model_name}_{dataset}_{pruning_method}_p{pruning_ratio}"
    
    print(f"\n{'='*70}")
    print(f"Running: {experiment_name}")
    print(f"{'='*70}")
    
    # Training
    train_cmd = [
        "python", "train.py",
        "--model", model_name,
        "--dataset", dataset,
        "--pruning_method", pruning_method,
        "--pruning_ratio", str(pruning_ratio),
        "--epochs", str(epochs),
        "--experiment_name", experiment_name
    ]
    
    if model_name == "resnet":
        train_cmd.extend(["--resnet_depth", "18"])
    
    print("Training...")
    subprocess.run(train_cmd, check=True)
    
    # Evaluation
    eval_cmd = [
        "python", "evaluate.py",
        "--model", model_name,
        "--dataset", dataset,
        "--experiment_name", experiment_name,
        "--eval_ood",
        "--eval_robustness"
    ]
    
    if model_name == "resnet":
        eval_cmd.extend(["--resnet_depth", "18"])
    
    print("Evaluating...")
    subprocess.run(eval_cmd, check=True)
    
    return experiment_name


def collect_results(results_dir, experiment_names):
    """Collect all results into a summary"""
    all_results = []
    
    for exp_name in experiment_names:
        results_path = os.path.join(results_dir, f"{exp_name}_results.json")
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                result = json.load(f)
                result['experiment'] = exp_name
                all_results.append(result)
    
    # Create DataFrame
    df = pd.DataFrame(all_results)
    
    # Save summary
    summary_path = os.path.join(results_dir, "summary.csv")
    df.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")
    
    # Print summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    print(df.to_string(index=False))
    
    return df


def main():
    """Run all experiments"""
    # Configuration
    datasets = ['cifar10']  # Start with CIFAR-10
    models = ['resnet', 'transformer']
    pruning_methods = ['none', 'magnitude_l1', 'magnitude_l2', 'movement', 'structured']
    pruning_ratio = 0.5
    epochs = 50  # Reduced for faster experiments - adjust as needed
    
    experiment_names = []
    
    for dataset in datasets:
        for model in models:
            for pruning_method in pruning_methods:
                try:
                    exp_name = run_experiment(model, dataset, pruning_method, pruning_ratio, epochs)
                    experiment_names.append(exp_name)
                except Exception as e:
                    print(f"Error in experiment {model}_{dataset}_{pruning_method}: {e}")
                    continue
    
    # Collect results
    config = get_config()
    collect_results(config.save_dir, experiment_names)
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETED")
    print("="*70)


if __name__ == '__main__':
    main()

