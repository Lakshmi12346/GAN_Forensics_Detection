from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM for CNN backbone last conv layer.

    Usage:
        cam = GradCAM(model.backbone.layer4)
        heatmap = cam(imgs, target_class)
    """

    def __init__(self, target_layer: nn.Module) -> None:
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        def _forward_hook(_module, _inp, output):
            self.activations = output.detach()

        def _backward_hook(_module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(_forward_hook)
        self.target_layer.register_backward_hook(_backward_hook)

    def __call__(self, logits: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
        """Compute Grad-CAM heatmaps for a batch.

        Args:
            logits: model outputs [B, num_classes]
            target_indices: target class indices [B]
        Returns:
            heatmaps: [B, H, W] in [0,1]
        """
        if self.activations is None or self.gradients is None:
            raise RuntimeError("GradCAM hooks were not called. Run a forward & backward pass first.")

        B, C, H, W = self.activations.shape
        # One-hot for targets
        one_hot = torch.zeros_like(logits)
        one_hot[torch.arange(B), target_indices] = 1.0
        logits.backward(gradient=one_hot, retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1)  # [B, H, W]
        cam = F.relu(cam)
        cam_min = cam.view(B, -1).min(dim=1)[0].view(B, 1, 1)
        cam_max = cam.view(B, -1).max(dim=1)[0].view(B, 1, 1)
        heatmaps = (cam - cam_min) / (cam_max - cam_min + 1e-6)
        return heatmaps
