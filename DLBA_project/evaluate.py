"""
Evaluation script for calibration, OOD detection, and robustness.
"""
import torch
import numpy as np
from tqdm import tqdm
import os
import json
from utils.data_loader import get_data_loaders, get_ood_dataset
from evaluation.metrics import (
    expected_calibration_error,
    compute_auc_ood,
    evaluate_robustness
)
from train import get_model, get_num_classes


def evaluate_model(config, model_path=None):
    """Evaluate model on all metrics"""
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Get data loaders
    _, testloader = get_data_loaders(
        config.dataset, config.data_dir, config.batch_size, config.num_workers
    )
    
    # Load model
    num_classes = get_num_classes(config.dataset)
    model = get_model(config.model, num_classes, config.dataset, config.resnet_depth)
    
    if model_path and os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print(f"Loaded model from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            print("Using random initialization")
    else:
        print("Warning: No model checkpoint found, using random initialization")
    
    model = model.to(device)
    model.eval()
    
    results = {}
    
    # 1. Standard accuracy
    print("\n" + "="*50)
    print("Evaluating Standard Accuracy...")
    print("="*50)
    correct = 0
    total = 0
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(testloader, desc='Evaluating'):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
    
    accuracy = 100. * correct / total
    results['accuracy'] = accuracy
    print(f"Test Accuracy: {accuracy:.2f}%")
    
    # Combine all predictions
    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    # 2. Calibration (ECE)
    print("\n" + "="*50)
    print("Evaluating Calibration (ECE)...")
    print("="*50)
    ece = expected_calibration_error(all_labels, all_probs)
    results['ece'] = ece
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    
    # 3. OOD Detection (AUROC)
    if config.eval_ood:
        print("\n" + "="*50)
        print("Evaluating OOD Detection (AUROC)...")
        print("="*50)
        
        # Get in-distribution max probabilities
        in_dist_probs = np.max(all_probs, axis=1)
        
        # Get OOD dataset
        try:
            ood_loader = get_ood_dataset(None, config.dataset, config.data_dir)
            ood_probs = []
            
            with torch.no_grad():
                for inputs, _ in tqdm(ood_loader, desc='Evaluating OOD'):
                    inputs = inputs.to(device)
                    outputs = model(inputs)
                    probs = torch.softmax(outputs, dim=1)
                    max_probs = torch.max(probs, dim=1)[0]
                    ood_probs.append(max_probs.cpu())
            
            ood_probs = torch.cat(ood_probs, dim=0).numpy()
            
            # Compute AUROC
            auroc = compute_auc_ood(in_dist_probs, ood_probs)
            results['auroc'] = auroc
            print(f"OOD Detection AUROC: {auroc:.4f}")
        except Exception as e:
            print(f"OOD evaluation failed: {e}")
            results['auroc'] = None
    
    # 4. Robustness (FGSM/PGD)
    if config.eval_robustness:
        print("\n" + "="*50)
        print("Evaluating Robustness (FGSM/PGD)...")
        print("="*50)
        
        robustness_results = evaluate_robustness(
            model, testloader, device,
            fgsm_eps=config.fgsm_eps,
            pgd_eps=config.pgd_eps,
            pgd_steps=config.pgd_steps
        )
        results.update(robustness_results)
        print(f"Clean Accuracy: {robustness_results['clean_accuracy']*100:.2f}%")
        print(f"FGSM Accuracy: {robustness_results['fgsm_accuracy']*100:.2f}%")
        print(f"PGD Accuracy: {robustness_results['pgd_accuracy']*100:.2f}%")
    
    # Save results
    os.makedirs(config.save_dir, exist_ok=True)
    results_path = os.path.join(
        config.save_dir,
        f'{config.experiment_name}_results.json'
    )
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    return results


if __name__ == '__main__':
    from config import get_config
    config = get_config()
    
    # Try to find best checkpoint
    checkpoint_path = os.path.join(
        config.checkpoint_dir,
        f'{config.experiment_name}_best.pth'
    )
    
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(
            config.checkpoint_dir,
            f'{config.experiment_name}_latest.pth'
        )
    
    if config.resume:
        checkpoint_path = config.resume
    
    evaluate_model(config, checkpoint_path)

