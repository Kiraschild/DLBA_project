"""
Configuration file for the pruning and trust metrics project.
"""
import argparse

def get_config():
    parser = argparse.ArgumentParser(description='Pruning and Trust Metrics Evaluation')
    
    # Dataset
    parser.add_argument('--dataset', type=str, default='cifar10', 
                       choices=['cifar10', 'cifar100', 'imagenet'],
                       help='Dataset to use')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Directory to store/download datasets')
    
    # Model
    parser.add_argument('--model', type=str, default='resnet', 
                       choices=['resnet', 'transformer'],
                       help='Model architecture')
    parser.add_argument('--resnet_depth', type=int, default=18,
                       choices=[18, 34, 50, 101],
                       help='ResNet depth')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.1,
                       help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9,
                       help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                       help='Weight decay')
    parser.add_argument('--lr_schedule', type=str, default='cosine',
                       choices=['cosine', 'step'],
                       help='Learning rate schedule')
    
    # Pruning
    parser.add_argument('--pruning_method', type=str, default='magnitude_l1',
                       choices=['magnitude_l1', 'magnitude_l2', 'movement', 'structured', 'none'],
                       help='Pruning method')
    parser.add_argument('--pruning_ratio', type=float, default=0.5,
                       help='Target pruning ratio (0-1)')
    parser.add_argument('--pruning_iterative', action='store_true',
                       help='Use iterative pruning')
    parser.add_argument('--pruning_iterations', type=int, default=10,
                       help='Number of pruning iterations')
    
  
    parser.add_argument('--prune_only', action='store_true', default=False,
                    help='If set, load resume checkpoint, apply pruning mask and exit (no training / fine-tune)')

    # Evaluation
    parser.add_argument('--eval_ood', action='store_true',
                       help='Evaluate OOD detection')
    parser.add_argument('--eval_robustness', action='store_true',
                       help='Evaluate robustness to adversarial attacks')
    parser.add_argument('--fgsm_eps', type=float, default=0.03,
                       help='Epsilon for FGSM attack')
    parser.add_argument('--pgd_eps', type=float, default=0.03,
                       help='Epsilon for PGD attack')
    parser.add_argument('--pgd_steps', type=int, default=10,
                       help='Number of steps for PGD attack')
    
    # Experiment
    parser.add_argument('--experiment_name', type=str, default='baseline',
                       help='Experiment name for logging')
    parser.add_argument('--save_dir', type=str, default='./results',
                       help='Directory to save results')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    return parser.parse_args()

