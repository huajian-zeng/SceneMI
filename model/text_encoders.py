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


class CLIPTextEncoderFullSequence(nn.Module):
    """CLIP text encoder that returns full token sequence (not pooled).

    Instead of returning pooled [B, 512], returns [B, 77, 512] token sequence.
    This preserves per-token semantic information for cross-attention.
    """
    def __init__(self, clip_version: str = "ViT-B/32", device: str = "cuda"):
        super().__init__()
        import clip

        self.clip_version = clip_version
        self.device = device
        self.feature_dim = 512  # CLIP ViT-B/32 output dimension
        self.max_seq_len = 77  # CLIP's fixed sequence length

        # Load CLIP model
        self.model, _ = clip.load(clip_version, device="cpu", jit=False)
        clip.model.convert_weights(self.model)

        # Freeze weights
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode text and return full token sequence.

        Args:
            texts: List of text strings

        Returns:
            Tensor of shape [B, 77, 512] with token-level features
        """
        import clip

        device = next(self.model.parameters()).device
        tokens = clip.tokenize(texts, truncate=True).to(device)

        with torch.no_grad():
            # Get token embeddings
            x = self.model.token_embedding(tokens).type(self.model.dtype)  # [B, 77, 512]

            # Add positional embeddings
            x = x + self.model.positional_embedding.type(self.model.dtype)

            # Apply transformer
            x = x.permute(1, 0, 2)  # [77, B, 512]
            x = self.model.transformer(x)
            x = x.permute(1, 0, 2)  # [B, 77, 512]

            # Apply final layer norm
            x = self.model.ln_final(x).type(self.model.dtype)

        return x.float()

    def encode_text_with_mask(self, texts: List[str]) -> tuple:
        """Encode text and return sequence with attention mask.

        Args:
            texts: List of text strings

        Returns:
            Tuple of (features [B, 77, 512], mask [B, 77])
        """
        import clip

        device = next(self.model.parameters()).device
        tokens = clip.tokenize(texts, truncate=True).to(device)

        # Create attention mask (1 for valid tokens, 0 for padding)
        # In CLIP, EOS token is at a specific position, padding is after
        eot_token = self.model.vocab_size - 1  # End of text token
        mask = (tokens != 0).float()  # Non-padding positions

        features = self.encode_text(texts)
        return features, mask

    def to(self, device):
        self.model = self.model.to(device)
        self.device = device
        return self


class T5TextEncoder(nn.Module):
    """T5 text encoder for motion generation.

    Uses T5's encoder to get token-level representations.
    Based on MoLingo's approach for better text-motion alignment.

    Output dimension: 1024 (T5-large)
    """
    def __init__(self, model_name: str = "google/flan-t5-large", device: str = "cuda", max_length: int = 77):
        super().__init__()
        from transformers import T5EncoderModel, T5Tokenizer

        self.model_name = model_name
        self.device = device
        self.max_length = max_length

        # Determine feature dim based on model
        if "large" in model_name:
            self.feature_dim = 1024
        elif "base" in model_name:
            self.feature_dim = 768
        elif "small" in model_name:
            self.feature_dim = 512
        elif "xl" in model_name or "xxl" in model_name:
            self.feature_dim = 2048 if "xxl" in model_name else 2048
        else:
            self.feature_dim = 1024  # default to large

        # Load model and tokenizer
        print(f"Loading T5 encoder: {model_name}")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5EncoderModel.from_pretrained(model_name)

        # Freeze weights
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode text and return token sequence.

        Args:
            texts: List of text strings

        Returns:
            Tensor of shape [B, seq_len, feature_dim] with token-level features
        """
        device = next(self.model.parameters()).device

        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        # Disable autocast for T5 - it's not FP16 safe and causes NaN
        with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=False):
            outputs = self.model(**inputs)
            # outputs.last_hidden_state: [B, seq_len, feature_dim]
            features = outputs.last_hidden_state

        return features.float()

    def encode_text_with_mask(self, texts: List[str]) -> tuple:
        """Encode text and return sequence with attention mask.

        Args:
            texts: List of text strings

        Returns:
            Tuple of (features [B, seq_len, feature_dim], mask [B, seq_len])
        """
        device = next(self.model.parameters()).device

        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        # Disable autocast for T5 - it's not FP16 safe and causes NaN
        with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=False):
            outputs = self.model(**inputs)
            features = outputs.last_hidden_state

        # attention_mask: 1 for valid tokens, 0 for padding
        mask = inputs.attention_mask.float()

        return features.float(), mask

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
    elif encoder_type == "clip_full":
        clip_version = kwargs.get("clip_version", "ViT-B/32")
        device = kwargs.get("device", "cuda")
        return CLIPTextEncoderFullSequence(clip_version=clip_version, device=device)
    elif encoder_type == "siglip":
        model_name = kwargs.get("model_name", "google/siglip2-base-patch16-512")
        device = kwargs.get("device", "cuda")
        return SigLIPTextEncoder(model_name=model_name, device=device)
    elif encoder_type == "t5":
        model_name = kwargs.get("model_name", "google/flan-t5-large")
        device = kwargs.get("device", "cuda")
        max_length = kwargs.get("max_length", 64)
        return T5TextEncoder(model_name=model_name, device=device, max_length=max_length)
    else:
        raise ValueError(f"Unknown text encoder type: {encoder_type}. Choose 'clip', 'clip_full', 'siglip', or 't5'.")


def get_text_feature_dim(encoder_type: str, model_name: Optional[str] = None) -> int:
    """Get the output dimension for a text encoder type.

    Args:
        encoder_type: "clip", "clip_full", "siglip", or "t5"
        model_name: Optional model name for T5 variants

    Returns:
        Feature dimension
    """
    if encoder_type == "clip" or encoder_type == "clip_full":
        return 512
    elif encoder_type == "siglip":
        return 768
    elif encoder_type == "t5":
        if model_name:
            if "large" in model_name:
                return 1024
            elif "base" in model_name:
                return 768
            elif "small" in model_name:
                return 512
            elif "xxl" in model_name:
                return 4096
            elif "xl" in model_name:
                return 2048
        return 1024  # default to large
    else:
        raise ValueError(f"Unknown text encoder type: {encoder_type}")
