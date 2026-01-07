# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Preprocess text features for all text descriptions in the dataset.
Supports both CLIP and SigLIP text encoders.

This script computes text embeddings for all unique captions and saves them
as a dictionary for later use during training and sampling.

Usage:
    # Default: CLIP encoder
    python -m prepare.preprocess_text_features

    # Specify encoder type
    python -m prepare.preprocess_text_features --encoder_type clip
    python -m prepare.preprocess_text_features --encoder_type siglip

    # Process specific datasets
    python -m prepare.preprocess_text_features --datasets grab hot3d

Output:
    - dataset/GRAB_HANDS/clip_features_simple.pt (for CLIP)
    - dataset/GRAB_HANDS/siglip_features_simple.pt (for SigLIP)
    - etc.
"""

import os
import argparse
from collections import defaultdict
from tqdm import tqdm
import torch
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess text features')
    parser.add_argument('--encoder_type', type=str, default='clip',
                        choices=['clip', 'siglip'],
                        help='Text encoder type (clip or siglip)')
    parser.add_argument('--clip_version', type=str, default='ViT-B/32',
                        help='CLIP model version (only used when encoder_type=clip)')
    parser.add_argument('--siglip_model', type=str, default='google/siglip2-base-patch16-512',
                        help='SigLIP model name (only used when encoder_type=siglip)')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use for encoding')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for encoding')
    parser.add_argument('--datasets', nargs='+', default=['grab', 'hot3d'],
                        choices=['grab', 'hot3d', 'egodex'],
                        help='Datasets to process')
    return parser.parse_args()


def load_text_encoder(encoder_type, clip_version='ViT-B/32', siglip_model=None, device='cuda'):
    """Load text encoder using the unified interface."""
    from model.text_encoders import get_text_encoder

    print(f'Loading {encoder_type.upper()} text encoder...')

    encoder = get_text_encoder(
        encoder_type=encoder_type,
        clip_version=clip_version,
        model_name=siglip_model,
        device=device
    )

    print(f'  Feature dimension: {encoder.feature_dim}')
    return encoder


def extract_captions_from_text_dir(text_dir):
    """Extract all unique captions from a text directory."""
    captions = set()
    if not os.path.exists(text_dir):
        print(f'  Text directory not found: {text_dir}')
        return captions

    text_files = [f for f in os.listdir(text_dir) if f.endswith('.txt')]
    print(f'  Found {len(text_files)} text files in {text_dir}')

    for filename in tqdm(text_files, desc=f'  Reading {os.path.basename(text_dir)}'):
        filepath = os.path.join(text_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        # Format: caption#tokens#f_tag#to_tag
                        parts = line.split('#')
                        if len(parts) >= 1:
                            caption = parts[0].strip()
                            if caption:
                                captions.add(caption)
        except Exception as e:
            print(f'  Error reading {filepath}: {e}')

    return captions


def encode_captions_batch(encoder, captions, batch_size=256):
    """Encode captions in batches using the text encoder."""
    caption_list = list(captions)
    embeddings = {}

    print(f'  Encoding {len(caption_list)} unique captions...')

    for i in tqdm(range(0, len(caption_list), batch_size), desc='  Encoding'):
        batch_captions = caption_list[i:i + batch_size]

        # Encode using unified interface
        batch_embeddings = encoder.encode_text(batch_captions).cpu()

        # Store
        for j, caption in enumerate(batch_captions):
            embeddings[caption] = batch_embeddings[j]

    return embeddings


def process_dataset(dataset_name, data_root, encoder, encoder_type, batch_size):
    """Process a single dataset."""
    print(f'\nProcessing {dataset_name} dataset at {data_root}')

    if not os.path.exists(data_root):
        print(f'  Dataset root not found: {data_root}')
        return

    # Define text directories to process
    text_dirs = {
        'simple': os.path.join(data_root, 'texts_simple'),
        'detailed': os.path.join(data_root, 'texts_detailed'),
        'grasp': os.path.join(data_root, 'texts_grasp'),
    }

    for text_type, text_dir in text_dirs.items():
        if not os.path.exists(text_dir):
            print(f'  Skipping {text_type} (directory not found)')
            continue

        print(f'\n  Processing {text_type} texts...')

        # Extract captions
        captions = extract_captions_from_text_dir(text_dir)
        if not captions:
            print(f'  No captions found in {text_dir}')
            continue

        print(f'  Found {len(captions)} unique captions')

        # Encode captions
        embeddings = encode_captions_batch(encoder, captions, batch_size)

        # Save embeddings with encoder-specific filename
        output_path = os.path.join(data_root, f'{encoder_type}_features_{text_type}.pt')
        torch.save(embeddings, output_path)
        print(f'  Saved {encoder_type.upper()} features to {output_path}')
        print(f'  File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB')


def main():
    args = parse_args()

    # Check device
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA not available, falling back to CPU')
        args.device = 'cpu'

    # Load text encoder
    encoder = load_text_encoder(
        encoder_type=args.encoder_type,
        clip_version=args.clip_version,
        siglip_model=args.siglip_model,
        device=args.device
    )

    # Dataset roots
    dataset_roots = {
        'grab': 'dataset/GRAB_HANDS',
        'hot3d': 'dataset/HOT3D_HANDS',
        'egodex': 'dataset/EGODEX_HANDS',
    }

    # Process each dataset
    for dataset_name in args.datasets:
        if dataset_name in dataset_roots:
            data_root = dataset_roots[dataset_name]
            process_dataset(dataset_name, data_root, encoder, args.encoder_type, args.batch_size)

    print(f'\nDone! {args.encoder_type.upper()} text features have been preprocessed.')
    print('To use precomputed features during training, add --use_precomputed_clip to your training command.')
    if args.encoder_type == 'siglip':
        print('Also add --text_encoder_type siglip to match the encoder type.')


if __name__ == '__main__':
    main()
