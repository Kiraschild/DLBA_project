"""
Training script with pruning support.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
from utils.data_loader import get_data_loaders
from models.resnet import ResNet18, ResNet34, ResNet50, ResNet101
from models.transformer import create_vit_small
from pruning.methods import get_pruning_method


def get_model(model_name, num_classes, dataset, resnet_depth=18):
    """Factory function to get model"""
    if model_name == 'resnet':
        if resnet_depth == 18:
            return ResNet18(num_classes=num_classes, dataset=dataset)
        elif resnet_depth == 34:
            return ResNet34(num_classes=num_classes, dataset=dataset)
        elif resnet_depth == 50:
            return ResNet50(num_classes=num_classes, dataset=dataset)
        elif resnet_depth == 101:
            return ResNet101(num_classes=num_classes, dataset=dataset)
    elif model_name == 'transformer':
        return create_vit_small(num_classes=num_classes, dataset=dataset)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def get_num_classes(dataset):
    """Get number of classes for dataset"""
    if dataset == 'cifar10':
        return 10
    elif dataset == 'cifar100':
        return 100
    elif dataset == 'imagenet':
        return 1000
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def train_epoch(model, trainloader, criterion, optimizer, device, pruning_method=None):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in tqdm(trainloader, desc='Training'):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Update importance for movement pruning
        if pruning_method is not None and hasattr(pruning_method, 'update_importance'):
            pruning_method.update_importance()
        
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(trainloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def validate(model, testloader, criterion, device):
    """Validate the model"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(testloader, desc='Validating'):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    test_loss /= len(testloader)
    test_acc = 100. * correct / total
    return test_loss, test_acc


def train_model(config):
    """Main training function"""
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Get data loaders
    trainloader, testloader = get_data_loaders(
        config.dataset, config.data_dir, config.batch_size, config.num_workers
    )
    
    # Get model
    num_classes = get_num_classes(config.dataset)
    model = get_model(config.model, num_classes, config.dataset, config.resnet_depth)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay
    )
    
    # Learning rate scheduler
    if config.lr_schedule == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    else:  # step
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
        # ----- Resume loading (if provided) -----
    if getattr(config, 'resume', None):
        if os.path.exists(config.resume):
            print(f"Loading resume checkpoint from: {config.resume}")
            checkpoint = torch.load(config.resume, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print("Loaded model_state_dict from resume.")
            else:
                # if checkpoint is a raw state_dict
                model.load_state_dict(checkpoint)
                print("Loaded state_dict from resume.")
            # optionally restore optimizer state if present
            if 'optimizer_state_dict' in checkpoint:
                try:
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    print("Loaded optimizer_state_dict from resume.")
                except Exception as e:
                    print("Warning: couldn't load optimizer_state_dict:", e)
        else:
            print(f"Warning: resume path not found: {config.resume}")
    # ------------------------------------------

    
    
        # Pruning setup
    pruning_method = None
    if config.pruning_method != 'none':
        pruning_method = get_pruning_method(
            config.pruning_method, model, config.pruning_ratio
        )

    # If prune-only mode requested: apply mask to the loaded model and exit (no training)
    if getattr(config, 'prune_only', False):
        if pruning_method is None:
            raise ValueError("prune_only requested but no pruning_method specified")
        print("PRUNE_ONLY mode: computing and applying pruning mask to loaded checkpoint (no training)...")
        pruning_method.compute_mask()
        # debug: optional per-layer sparsity print helper
        try:
            def _print_layer_sparsity(masks):
                for n, m in masks.items():
                    print(f"{n}: sparsity {(m == 0).float().mean().item():.2%}")
            _print_layer_sparsity(pruning_method.masks)
        except Exception:
            pass
        pruning_method.apply_mask()
        sparsity = pruning_method.get_sparsity()
        print(f"Pruning applied. Global sparsity: {sparsity:.2%}")

        # Immediate evaluation (no fine-tune)
        test_loss, test_acc = validate(model, testloader, criterion, device)
        print(f"Post-prune (no fine-tune) -> Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

        # Save pruned checkpoint
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        pruned_path = os.path.join(config.checkpoint_dir, f'{config.experiment_name}_pruned.pth')
        torch.save({'model_state_dict': model.state_dict()}, pruned_path)
        print(f"Saved pruned checkpoint to: {pruned_path}")

        return model

    # If not prune_only, continue to normal training loop below
    best_acc = 0.0
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    for epoch in range(config.epochs):
        ...


    
    for epoch in range(config.epochs):
        print(f'\nEpoch {epoch+1}/{config.epochs}')
        print('-' * 50)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, trainloader, criterion, optimizer, device, pruning_method
        )
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        
        # Validate
        test_loss, test_acc = validate(model, testloader, criterion, device)
        print(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
        
        scheduler.step()
        
        # Apply pruning (if using iterative pruning)
        if pruning_method is not None and config.pruning_iterative:
            if (epoch + 1) % (config.epochs // config.pruning_iterations) == 0:
                print(f"Applying pruning at epoch {epoch+1}")
                pruning_method.compute_mask()
                pruning_method.apply_mask()
                sparsity = pruning_method.get_sparsity()
                print(f"Current sparsity: {sparsity:.2%}")
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            checkpoint_path = os.path.join(
                config.checkpoint_dir,
                f'{config.experiment_name}_best.pth'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'pruning_method': config.pruning_method,
                'pruning_ratio': config.pruning_ratio,
            }, checkpoint_path)
            print(f'Best model saved with accuracy: {best_acc:.2f}%')
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            config.checkpoint_dir,
            f'{config.experiment_name}_latest.pth'
        )
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'test_acc': test_acc,
        }, checkpoint_path)
    
    # Apply pruning one final time if not iterative
    if pruning_method is not None and not config.pruning_iterative:
        print("\nApplying final pruning...")
        pruning_method.compute_mask()
        pruning_method.apply_mask()
        sparsity = pruning_method.get_sparsity()
        print(f"Final sparsity: {sparsity:.2%}")
    
    print(f'\nTraining completed. Best accuracy: {best_acc:.2f}%')
    return model


if __name__ == '__main__':
    from config import get_config
    config = get_config()
    train_model(config)

