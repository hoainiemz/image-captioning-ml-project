"""
inference_utils.py

Utility functions for image captioning inference.
"""

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_and_process_image(image_path: str, image_size: int = 224) -> torch.Tensor:
    """
    Load image and apply standard ImageNet preprocessing.
    
    Returns:
        torch.Tensor [3, 224, 224] normalized for ResNet
    """
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])
    
    img = Image.open(image_path).convert('RGB')
    return transform(img)


def load_images_from_folder(folder_path: str) -> List[Tuple[str, torch.Tensor]]:
    """
    Load all images from folder.
    
    Returns:
        List of (image_name, tensor) tuples
    """
    folder = Path(folder_path)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    
    images = []
    for img_path in sorted(folder.iterdir()):
        if img_path.suffix.lower() in image_extensions:
            try:
                tensor = load_and_process_image(str(img_path))
                images.append((img_path.name, tensor))
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    
    return images


def ids_to_caption(ids: torch.Tensor, vocab) -> str:
    """Convert token IDs to caption text."""
    tokens = []
    for token_id in ids:
        token_id = token_id.item()
        if token_id == vocab.end_id:
            break
        tokens.append(vocab.idx2word[token_id])
    
    # Join and remove <start> if present
    caption = " ".join(tokens)
    caption = caption.replace("<start> ", "").replace("<start>", "")
    return caption.strip()


def plot_images_with_captions(
    image_paths: List[str],
    captions: List[str],
    originals: List[Image.Image],
    num_cols: int = 3,
    figsize: Tuple[int, int] = None
) -> None:
    """
    Plot images with captions in a grid.
    
    Args:
        image_paths: List of image filenames
        captions: List of generated captions
        originals: List of original PIL images
        num_cols: Number of columns in grid
        figsize: Figure size (width, height)
    """
    num_images = len(captions)
    num_rows = (num_images + num_cols - 1) // num_cols
    
    if figsize is None:
        figsize = (5 * num_cols, 5 * num_rows)
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    
    if num_rows == 1 and num_cols == 1:
        axes = [[axes]]
    elif num_rows == 1 or num_cols == 1:
        axes = axes.reshape(num_rows, num_cols)
    
    for idx in range(num_rows * num_cols):
        row = idx // num_cols
        col = idx % num_cols
        ax = axes[row, col]
        
        if idx < len(captions):
            ax.imshow(originals[idx])
            ax.set_title(f"{image_paths[idx]}\n{captions[idx]}", fontsize=10, wrap=True)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.show()


__all__ = [
    "load_and_process_image",
    "load_images_from_folder",
    "ids_to_caption",
    "plot_images_with_captions",
]
