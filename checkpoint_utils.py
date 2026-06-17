"""
checkpoint_utils.py

Utilities for loading checkpoints saved from FeatureLSTMCaptioner
and converting them to ResNet50LSTMCaptioner for inference.
"""

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

from models.resnet_lstm_caption_model import FeatureLSTMCaptioner, ResNet50LSTMCaptioner


def load_feature_captioner_checkpoint(
    checkpoint_path: str,
    vocab_size: int,
    pad_id: int,
    image_feature_dim: int = 2048,
    embed_dim: int = 512,
    hidden_dim: int = 512,
    num_layers: int = 1,
    dropout: float = 0.0,
    device: str = "cpu",
) -> FeatureLSTMCaptioner:
    """
    Load checkpoint trained with FeatureLSTMCaptioner.
    
    Args:
        checkpoint_path: Path to checkpoint file
        vocab_size: Vocabulary size
        pad_id: Padding token ID
        image_feature_dim: Dimension of image features (default: 2048)
        embed_dim: Embedding dimension
        hidden_dim: LSTM hidden dimension
        num_layers: Number of LSTM layers
        dropout: Dropout rate
        device: Device to load model on
    
    Returns:
        Loaded FeatureLSTMCaptioner model
    """
    model = FeatureLSTMCaptioner(
        vocab_size=vocab_size,
        pad_id=pad_id,
        image_feature_dim=image_feature_dim,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


def convert_feature_captioner_to_resnet_captioner(
    feature_model: FeatureLSTMCaptioner,
    vocab_size: int,
    pad_id: int,
    embed_dim: int = 512,
    hidden_dim: int = 512,
    num_layers: int = 1,
    dropout: float = 0.0,
    device: str = "cpu",
) -> ResNet50LSTMCaptioner:
    """
    Convert FeatureLSTMCaptioner decoder weights to ResNet50LSTMCaptioner.
    
    This is useful because:
    - During training: Use FeatureLSTMCaptioner (fast - precomputed features)
    - During inference: Use ResNet50LSTMCaptioner (end-to-end on new images)
    
    Args:
        feature_model: Trained FeatureLSTMCaptioner
        vocab_size: Vocabulary size
        pad_id: Padding token ID
        embed_dim: Embedding dimension
        hidden_dim: LSTM hidden dimension
        num_layers: Number of LSTM layers
        dropout: Dropout rate
        device: Device to create model on
    
    Returns:
        ResNet50LSTMCaptioner with decoder weights from feature_model
    """
    # Create ResNet50LSTMCaptioner (with frozen ResNet50 encoder)
    model = ResNet50LSTMCaptioner(
        vocab_size=vocab_size,
        pad_id=pad_id,
        trainable_resnet=False,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    
    # Extract decoder state dict from feature model
    feature_decoder_state = feature_model.decoder.state_dict()
    
    # Load decoder weights into ResNet50LSTMCaptioner
    model.decoder.load_state_dict(feature_decoder_state)
    
    model.eval()
    return model


def load_checkpoint_for_inference(
    checkpoint_path: str,
    vocab_size: int,
    pad_id: int,
    image_feature_dim: int = 2048,
    embed_dim: int = 512,
    hidden_dim: int = 512,
    num_layers: int = 1,
    dropout: float = 0.0,
    device: str = "cpu",
) -> ResNet50LSTMCaptioner:
    """
    Convenience function: Load FeatureLSTMCaptioner checkpoint and convert to
    ResNet50LSTMCaptioner for inference.
    
    Args:
        checkpoint_path: Path to checkpoint file
        vocab_size: Vocabulary size
        pad_id: Padding token ID
        image_feature_dim: Dimension of image features (default: 2048)
        embed_dim: Embedding dimension
        hidden_dim: LSTM hidden dimension
        num_layers: Number of LSTM layers
        dropout: Dropout rate
        device: Device to load model on
    
    Returns:
        ResNet50LSTMCaptioner ready for inference on new images
    """
    # Load feature model
    feature_model = load_feature_captioner_checkpoint(
        checkpoint_path=checkpoint_path,
        vocab_size=vocab_size,
        pad_id=pad_id,
        image_feature_dim=image_feature_dim,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        device=device,
    )
    
    # Convert to ResNet50 model
    resnet_model = convert_feature_captioner_to_resnet_captioner(
        feature_model=feature_model,
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        device=device,
    )
    
    return resnet_model


def load_resnet_captioner_checkpoint(
    checkpoint_path: str,
    vocab_size: int,
    pad_id: int,
    trainable_resnet: bool = False,
    embed_dim: int = 512,
    hidden_dim: int = 512,
    num_layers: int = 1,
    dropout: float = 0.0,
    device: str = "cpu",
) -> ResNet50LSTMCaptioner:
    """
    Load checkpoint trained directly with ResNet50LSTMCaptioner.
    
    Use this if checkpoint was saved from ResNet50LSTMCaptioner.
    
    Args:
        checkpoint_path: Path to checkpoint file
        vocab_size: Vocabulary size
        pad_id: Padding token ID
        trainable_resnet: Whether ResNet50 encoder is trainable
        embed_dim: Embedding dimension
        hidden_dim: LSTM hidden dimension
        num_layers: Number of LSTM layers
        dropout: Dropout rate
        device: Device to load model on
    
    Returns:
        Loaded ResNet50LSTMCaptioner model
    """
    model = ResNet50LSTMCaptioner(
        vocab_size=vocab_size,
        pad_id=pad_id,
        trainable_resnet=trainable_resnet,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


__all__ = [
    "load_feature_captioner_checkpoint",
    "convert_feature_captioner_to_resnet_captioner",
    "load_checkpoint_for_inference",
    "load_resnet_captioner_checkpoint",
]
