"""
Example script to demonstrate pruning a ResNet on CIFAR-10.

This script trains a small ResNet for a few epochs, applies the selected
pruning method, optionally fine-tunes the pruned model, and prints accuracy
before and after pruning.
"""
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from utils.data_loader import get_data_loaders
from models.resnet import ResNet18, ResNet34, ResNet50, ResNet101
from pruning.methods import get_pruning_method
from train import train_epoch, validate


RESNET_FACTORIES = {
    18: ResNet18,
    34: ResNet34,
    50: ResNet50,
    101: ResNet101,
}


def build_model(depth: int, device: torch.device) -> torch.nn.Module:
    if depth not in RESNET_FACTORIES:
        raise ValueError(f"Unsupported ResNet depth {depth}. Choose from {list(RESNET_FACTORIES)}.")
    model = RESNET_FACTORIES[depth](num_classes=10, dataset="cifar10")
    return model.to(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResNet pruning demo on CIFAR-10")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory for CIFAR-10 data")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="Data loader workers")
    parser.add_argument("--resnet_depth", type=int, default=18, choices=[18, 34, 50, 101], help="ResNet depth")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--pretrain_epochs", type=int, default=4, help="Number of epochs before pruning")
    parser.add_argument("--finetune_epochs", type=int, default=2, help="Number of fine-tuning epochs after pruning")
    parser.add_argument(
        "--pruning_method",
        type=str,
        default="magnitude_l1",
        choices=["magnitude_l1", "magnitude_l2", "movement", "structured"],
        help="Pruning method to apply",
    )
    parser.add_argument("--pruning_ratio", type=float, default=0.5, help="Fraction of weights/channels to prune")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run on")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading CIFAR-10 data...")
    trainloader, testloader = get_data_loaders("cifar10", args.data_dir, args.batch_size, args.num_workers)

    print(f"Building ResNet-{args.resnet_depth} model...")
    model = build_model(args.resnet_depth, device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    # 1. Pre-train
    print("\n=== Pre-pruning training ===")
    for epoch in range(args.pretrain_epochs):
        train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, device)
        print(f"[Pretrain][Epoch {epoch + 1}/{args.pretrain_epochs}] loss={train_loss:.4f} acc={train_acc:.2f}%")

    baseline_loss, baseline_acc = validate(model, testloader, criterion, device)
    print(f"\nBaseline accuracy before pruning: {baseline_acc:.2f}% (loss={baseline_loss:.4f})")

    # 2. Apply pruning mask
    print("\n=== Applying pruning ===")
    pruning_method = get_pruning_method(args.pruning_method, model, args.pruning_ratio)
    pruning_method.compute_mask()
    pruning_method.apply_mask()
    sparsity = pruning_method.get_sparsity()
    print(f"Overall sparsity after pruning: {sparsity:.2%}")

    pruned_loss, pruned_acc = validate(model, testloader, criterion, device)
    print(f"Accuracy immediately after pruning: {pruned_acc:.2f}% (loss={pruned_loss:.4f})")

    # 3. Optional fine-tuning to recover accuracy
    if args.finetune_epochs > 0:
        print("\n=== Fine-tuning pruned model ===")
        ft_optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr * 0.1,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        for epoch in range(args.finetune_epochs):
            train_loss, train_acc = train_epoch(
                model, trainloader, criterion, ft_optimizer, device, pruning_method=pruning_method
            )
            print(f"[Finetune][Epoch {epoch + 1}/{args.finetune_epochs}] loss={train_loss:.4f} acc={train_acc:.2f}%")

        finetuned_loss, finetuned_acc = validate(model, testloader, criterion, device)
        print(f"\nAccuracy after fine-tuning: {finetuned_acc:.2f}% (loss={finetuned_loss:.4f})")

    print("\nDemo complete. You can inspect sparsity, accuracy, and checkpoint files to understand pruning effects.")


if __name__ == "__main__":
    main()

