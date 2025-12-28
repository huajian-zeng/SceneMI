# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Text encoders for motion generation models.

Supports CLIP and SigLIP text encoders with a unified interface.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class CLIPTextEncoder(nn.Module):
    """CLIP text encoder wrapper.

    Uses OpenAI's CLIP model for text encoding.
    Output dimension: 512 (ViT-B/32)
    """
    def __init__(self, clip_version: str = "ViT-B/32", device: str = "cuda"):
        super().__init__()
        import clip

        self.clip_version = clip_version
        self.device = device
        self.feature_dim = 512  # CLIP ViT-B/32 output dimension

        # Load CLIP model
        self.model, _ = clip.load(clip_version, device="cpu", jit=False)
        clip.model.convert_weights(self.model)

        # Freeze weights
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode a list of text strings into feature vectors.

        Args:
            texts: List of text strings

        Returns:
            Tensor of shape [B, 512] with normalized text features
        """
        import clip

        device = next(self.model.parameters()).device
        tokens = clip.tokenize(texts, truncate=True).to(device)

        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
            # Normalize
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.float()

    def to(self, device):
        self.model = self.model.to(device)
        self.device = device
        return self


class SigLIPTextEncoder(nn.Module):
    """SigLIP text encoder wrapper.

    Uses Google's SigLIP model for text encoding.
    Output dimension: 768 (base model)

    Based on: /home/huajianzeng/project/scene/scripts/generate_text_features.py
    """
    def __init__(self, model_name: str = "google/siglip2-base-patch16-512", device: str = "cuda"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.feature_dim = 768  # SigLIP base model output dimension

        # Load model and tokenizer
        print(f"Loading SigLIP model: {model_name}")
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Freeze weights
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode a list of text strings into feature vectors.

        Args:
            texts: List of text strings

        Returns:
            Tensor of shape [B, 768] with normalized text features
        """
        device = next(self.model.parameters()).device

        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=64,  # SigLIP default
            truncation=True,
            return_tensors="pt",
        ).to(device)

        # Get features
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            # Normalize
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.float()

    def to(self, device):
        self.model = self.model.to(device)
        self.device = device
        return self


def get_text_encoder(encoder_type: str, **kwargs) -> nn.Module:
    """Factory function to get text encoder.

    Args:
        encoder_type: "clip" or "siglip"
        **kwargs: Additional arguments for the encoder
            - clip_version: CLIP model version (default: "ViT-B/32")
            - model_name: SigLIP model name (default: "google/siglip2-base-patch16-512")
            - device: Device to load model on (default: "cuda")

    Returns:
        Text encoder instance
    """
    if encoder_type == "clip":
        clip_version = kwargs.get("clip_version", "ViT-B/32")
        device = kwargs.get("device", "cuda")
        return CLIPTextEncoder(clip_version=clip_version, device=device)
    elif encoder_type == "siglip":
        model_name = kwargs.get("model_name", "google/siglip2-base-patch16-512")
        device = kwargs.get("device", "cuda")
        return SigLIPTextEncoder(model_name=model_name, device=device)
    else:
        raise ValueError(f"Unknown text encoder type: {encoder_type}. Choose 'clip' or 'siglip'.")


def get_text_feature_dim(encoder_type: str) -> int:
    """Get the output dimension for a text encoder type.

    Args:
        encoder_type: "clip" or "siglip"

    Returns:
        Feature dimension (512 for CLIP, 768 for SigLIP)
    """
    if encoder_type == "clip":
        return 512
    elif encoder_type == "siglip":
        return 768
    else:
        raise ValueError(f"Unknown text encoder type: {encoder_type}")
