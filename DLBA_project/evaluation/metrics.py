"""
Evaluation metrics: ECE (calibration), AUROC (OOD detection), Robustness (FGSM/PGD).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score


def expected_calibration_error(y_true, y_pred_proba, n_bins=15):
    """
    Compute Expected Calibration Error (ECE).
    
    Args:
        y_true: True labels (tensor or numpy array)
        y_pred_proba: Predicted probabilities (tensor or numpy array), shape [N, num_classes]
        n_bins: Number of bins for calibration
    
    Returns:
        ECE score (float)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred_proba, torch.Tensor):
        y_pred_proba = y_pred_proba.cpu().numpy()
    
    y_pred = np.argmax(y_pred_proba, axis=1)
    confidences = np.max(y_pred_proba, axis=1)
    accuracies = (y_pred == y_true).astype(float)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    total_samples = len(y_true)
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def compute_auc_ood(in_dist_probs, ood_dist_probs):
    """
    Compute AUROC for OOD detection.
    
    Args:
        in_dist_probs: Maximum probabilities for in-distribution samples [N]
        ood_dist_probs: Maximum probabilities for out-of-distribution samples [M]
    
    Returns:
        AUROC score (float)
    """
    if isinstance(in_dist_probs, torch.Tensor):
        in_dist_probs = in_dist_probs.cpu().numpy()
    if isinstance(ood_dist_probs, torch.Tensor):
        ood_dist_probs = ood_dist_probs.cpu().numpy()
    
    # Higher confidence = more likely in-distribution
    y_true = np.concatenate([np.ones(len(in_dist_probs)), np.zeros(len(ood_dist_probs))])
    y_scores = np.concatenate([in_dist_probs, ood_dist_probs])
    
    if len(np.unique(y_true)) == 1:
        # All samples are same class, return 0.5
        return 0.5
    
    return roc_auc_score(y_true, y_scores)


class FGSMAttack:
    """Fast Gradient Sign Method (FGSM) attack"""
    def __init__(self, model, eps=0.03):
        self.model = model
        self.eps = eps

    def attack(self, images, labels):
        """Generate FGSM adversarial examples"""
        images = images.clone().detach().requires_grad_(True)
        outputs = self.model(images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        
        # Compute gradient
        self.model.zero_grad()
        loss.backward()
        
        # Generate adversarial examples
        perturbed_images = images + self.eps * images.grad.sign()
        perturbed_images = torch.clamp(perturbed_images, 0, 1)
        
        return perturbed_images.detach()


class PGDAttack:
    """Projected Gradient Descent (PGD) attack"""
    def __init__(self, model, eps=0.03, alpha=0.01, steps=10, random_start=True):
        self.model = model
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start

    def attack(self, images, labels):
        """Generate PGD adversarial examples"""
        images = images.clone().detach()
        
        if self.random_start:
            # Random initialization within epsilon ball
            noise = torch.randn_like(images) * self.eps
            perturbed_images = images + noise
            perturbed_images = torch.clamp(perturbed_images, 0, 1)
        else:
            perturbed_images = images.clone()
        
        for _ in range(self.steps):
            perturbed_images = perturbed_images.clone().detach().requires_grad_(True)
            outputs = self.model(perturbed_images)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            
            self.model.zero_grad()
            loss.backward()
            
            # Update perturbation
            perturbed_images = perturbed_images + self.alpha * perturbed_images.grad.sign()
            
            # Project back to epsilon ball
            delta = perturbed_images - images
            delta = torch.clamp(delta, -self.eps, self.eps)
            perturbed_images = images + delta
            perturbed_images = torch.clamp(perturbed_images, 0, 1)
        
        return perturbed_images.detach()


def evaluate_robustness(model, dataloader, device, fgsm_eps=0.03, pgd_eps=0.03, pgd_steps=10):
    """
    Evaluate model robustness to adversarial attacks.
    
    Returns:
        dict with clean accuracy, FGSM accuracy, PGD accuracy
    """
    model.eval()
    fgsm_attack = FGSMAttack(model, eps=fgsm_eps)
    pgd_attack = PGDAttack(model, eps=pgd_eps, steps=pgd_steps)
    
    clean_correct = 0
    fgsm_correct = 0
    pgd_correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            batch_size = images.size(0)
            
            # Clean accuracy
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            clean_correct += (predicted == labels).sum().item()
            
            # FGSM attack
            fgsm_images = fgsm_attack.attack(images, labels)
            fgsm_outputs = model(fgsm_images)
            _, fgsm_predicted = torch.max(fgsm_outputs.data, 1)
            fgsm_correct += (fgsm_predicted == labels).sum().item()
            
            # PGD attack
            pgd_images = pgd_attack.attack(images, labels)
            pgd_outputs = model(pgd_images)
            _, pgd_predicted = torch.max(pgd_outputs.data, 1)
            pgd_correct += (pgd_predicted == labels).sum().item()
            
            total += batch_size
    
    return {
        'clean_accuracy': clean_correct / total,
        'fgsm_accuracy': fgsm_correct / total,
        'pgd_accuracy': pgd_correct / total
    }

