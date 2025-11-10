"""
Pruning methods: magnitude (L1/L2), movement, and structured pruning.
"""
import torch
import torch.nn as nn
import numpy as np


class PruningMethod:
    """Base class for pruning methods"""
    def __init__(self, model, pruning_ratio):
        self.model = model
        self.pruning_ratio = pruning_ratio
        self.masks = {}

    def compute_mask(self):
        """Compute pruning masks for all prunable layers"""
        raise NotImplementedError

    def apply_mask(self):
        """Apply masks to the model"""
        for name, param in self.model.named_parameters():
            if name in self.masks:
                param.data *= self.masks[name]

    def get_sparsity(self):
        """Calculate overall sparsity"""
        if len(self.masks) == 0:
            return 0.0
        total_params = 0
        pruned_params = 0
        for mask in self.masks.values():
            total_params += mask.numel()
            pruned_params += (mask == 0).sum().item()
        return pruned_params / total_params if total_params > 0 else 0


class MagnitudePruning(PruningMethod):
    """Magnitude-based pruning (L1 or L2 norm)"""
    def __init__(self, model, pruning_ratio, norm='l1'):
        super().__init__(model, pruning_ratio)
        self.norm = norm

    def compute_mask(self):
        """Compute masks based on weight magnitude"""
        # Collect all weights for threshold calculation
        all_weights = []
        weight_dict = {}
        
        for name, param in self.model.named_parameters():
            if len(param.shape) >= 2:  # Only prune conv and linear layers
                if self.norm == 'l1':
                    weights = param.data.abs()
                else:  # l2
                    weights = param.data.pow(2)
                all_weights.append(weights.flatten())
                weight_dict[name] = weights

        # Global threshold
        all_weights = torch.cat(all_weights)
        threshold = torch.kthvalue(all_weights, int(len(all_weights) * self.pruning_ratio))[0]

        # Create masks
        for name, param in self.model.named_parameters():
            if name in weight_dict:
                if self.norm == 'l1':
                    self.masks[name] = (param.data.abs() > threshold).float()
                else:
                    self.masks[name] = (param.data.pow(2) > threshold).float()
            else:
                self.masks[name] = torch.ones_like(param.data)


class MovementPruning(PruningMethod):
    """Movement-based pruning - tracks importance via gradient movements"""
    def __init__(self, model, pruning_ratio, momentum=0.99):
        super().__init__(model, pruning_ratio)
        self.momentum = momentum
        self.importance = {}
        self.initialize_importance()

    def initialize_importance(self):
        """Initialize importance scores"""
        for name, param in self.model.named_parameters():
            if len(param.shape) >= 2:
                self.importance[name] = torch.zeros_like(param.data)

    def update_importance(self):
        """Update importance scores based on gradients"""
        for name, param in self.model.named_parameters():
            if name in self.importance and param.grad is not None:
                # Importance = accumulated gradient * weight
                grad_movement = param.grad.data.abs() * param.data.abs()
                self.importance[name] = (
                    self.momentum * self.importance[name] + 
                    (1 - self.momentum) * grad_movement
                )

    def compute_mask(self):
        """Compute masks based on importance scores"""
        # Collect all importance scores
        all_importance = []
        importance_dict = {}
        
        for name in self.importance:
            all_importance.append(self.importance[name].flatten())
            importance_dict[name] = self.importance[name]

        # Global threshold
        if len(all_importance) > 0:
            all_importance = torch.cat(all_importance)
            threshold = torch.kthvalue(
                all_importance, 
                int(len(all_importance) * (1 - self.pruning_ratio))
            )[0]

            # Create masks
            for name, param in self.model.named_parameters():
                if name in importance_dict:
                    self.masks[name] = (self.importance[name] >= threshold).float()
                else:
                    self.masks[name] = torch.ones_like(param.data)


class StructuredPruning(PruningMethod):
    def __init__(self, model, pruning_ratio, structure='channel'):
        super().__init__(model, pruning_ratio)
        self.structure = structure

    def compute_mask(self):
        channel_scores = {}

        # compute per-output-channel (or per-neuron) scores
        for name, param in self.model.named_parameters():
            p = param.detach()
            lname = name.lower()
            if 'conv' in lname and p.dim() == 4:
                # param.shape = (out_channels, in_channels, kH, kW)
                scores = p.view(p.size(0), -1).norm(p=2, dim=1)  # (out_channels,)
                channel_scores[name] = scores.to(p.device)
            elif ('fc' in lname or 'linear' in lname or 'head' in lname) and p.dim() == 2:
                scores = p.norm(p=2, dim=1)  # (out_features,)
                channel_scores[name] = scores.to(p.device)

        if len(channel_scores) == 0:
            return

        # Per-layer pruning: prune fixed fraction per layer, keep at least 1 channel
        for name, scores in channel_scores.items():
            n_channels = scores.numel()
            k_prune = int(n_channels * self.pruning_ratio)
            # ensure we keep at least 1 channel
            k_prune = max(0, min(k_prune, n_channels - 1))
            if k_prune == 0:
                # keep all channels
                keep_mask = torch.ones_like(scores, dtype=torch.float32, device=scores.device)
            else:
                # find indices of channels to prune (k smallest)
                _, idx_sorted = torch.sort(scores)  # ascending
                prune_idx = idx_sorted[:k_prune]
                keep_mask = torch.ones_like(scores, dtype=torch.float32, device=scores.device)
                keep_mask[prune_idx] = 0.0

            # build parameter mask
            p = dict(self.model.named_parameters())[name].detach()
            if p.dim() == 4 and 'conv' in name.lower():
                mask = keep_mask.view(-1, 1, 1, 1).expand_as(p)
                self.masks[name] = mask
            elif p.dim() == 2:
                mask = keep_mask.view(-1, 1).expand_as(p)
                self.masks[name] = mask
            else:
                self.masks[name] = torch.ones_like(p)


def get_pruning_method(method_name, model, pruning_ratio, **kwargs):
    """Factory function to get pruning method"""
    if method_name == 'magnitude_l1':
        return MagnitudePruning(model, pruning_ratio, norm='l1')
    elif method_name == 'magnitude_l2':
        return MagnitudePruning(model, pruning_ratio, norm='l2')
    elif method_name == 'movement':
        return MovementPruning(model, pruning_ratio, **kwargs)
    elif method_name == 'structured':
        return StructuredPruning(model, pruning_ratio, **kwargs)
    else:
        raise ValueError(f"Unknown pruning method: {method_name}")

