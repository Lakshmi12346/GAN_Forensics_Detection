from typing import List

import torch
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_attention_maps(attn_list: List[torch.Tensor], save_path: str) -> None:
    """Visualize averaged attention maps from a list of [B, heads, L, L] tensors."""
    if not attn_list:
        raise ValueError("No attention maps provided.")

    # Take the last map and average over batch and heads
    attn = attn_list[-1]  # [B, H, L, L]
    attn_mean = attn.mean(dim=(0, 1))  # [L, L]
    attn_mean = attn_mean.detach().cpu().numpy()

    plt.figure(figsize=(6, 5))
    sns.heatmap(attn_mean, cmap="viridis")
    plt.title("Average Self-Attention (last layer)")
    plt.xlabel("Key positions")
    plt.ylabel("Query positions")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
