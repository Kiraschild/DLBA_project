"""
Quick test script to verify the setup works.
Tests a single experiment with a small number of epochs.
"""
import torch
from config import get_config
from train import train_model
from evaluate import evaluate_model
import os


def quick_test():
    """Run a quick test with ResNet on CIFAR-10"""
    print("Running quick test...")
    print("="*70)
    
    # Create a minimal config for testing
    import argparse
    
    # Simulate command line args
    import sys
    original_argv = sys.argv
    sys.argv = [
        'quick_test.py',
        '--model', 'resnet',
        '--dataset', 'cifar10',
        '--pruning_method', 'magnitude_l1',
        '--pruning_ratio', '0.3',
        '--epochs', '2',  # Just 2 epochs for quick test
        '--batch_size', '64',
        '--experiment_name', 'quick_test',
        '--eval_ood',
        '--eval_robustness'
    ]
    
    try:
        config = get_config()
        
        print("\nTraining model...")
        model = train_model(config)
        
        print("\nEvaluating model...")
        checkpoint_path = os.path.join(
            config.checkpoint_dir,
            f'{config.experiment_name}_best.pth'
        )
        results = evaluate_model(config, checkpoint_path)
        
        print("\n" + "="*70)
        print("QUICK TEST COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"Results: {results}")
        
    except Exception as e:
        print(f"Error during quick test: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        sys.argv = original_argv
    
    return True


if __name__ == '__main__':
    quick_test()

