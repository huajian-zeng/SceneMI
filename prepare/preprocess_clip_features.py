"""
Preprocess CLIP features for all text descriptions in the dataset.
This script computes CLIP embeddings for all unique captions and saves them
as a dictionary for later use during training and sampling.

Usage:
    python -m prepare.preprocess_clip_features

    # Specify CLIP version
    python -m prepare.preprocess_clip_features --clip_version ViT-B/32

    # Process specific datasets
    python -m prepare.preprocess_clip_features --datasets grab hot3d

Output:
    - dataset/GRAB_HANDS/clip_features_simple.pt
    - dataset/GRAB_HANDS/clip_features_detailed.pt
    - dataset/HOT3D_HANDS/clip_features_detailed.pt (if HOT3D exists)
"""

import os
import argparse
from collections import defaultdict
from tqdm import tqdm
import torch
import clip


def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess CLIP features')
    parser.add_argument('--clip_version', type=str, default='ViT-B/32',
                        help='CLIP model version')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use for CLIP encoding')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for CLIP encoding')
    parser.add_argument('--datasets', nargs='+', default=['grab', 'hot3d'],
                        choices=['grab', 'hot3d'],
                        help='Datasets to process')
    return parser.parse_args()


def load_clip_model(clip_version, device):
    """Load and freeze CLIP model."""
    print(f'Loading CLIP model: {clip_version}')
    clip_model, _ = clip.load(clip_version, device=device, jit=False)
    clip.model.convert_weights(clip_model)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    return clip_model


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


def encode_captions_batch(clip_model, captions, device, batch_size=256):
    """Encode captions in batches using CLIP."""
    caption_list = list(captions)
    embeddings = {}

    print(f'  Encoding {len(caption_list)} unique captions...')

    for i in tqdm(range(0, len(caption_list), batch_size), desc='  Encoding'):
        batch_captions = caption_list[i:i + batch_size]

        # Tokenize
        tokens = clip.tokenize(batch_captions, truncate=True).to(device)

        # Encode
        with torch.no_grad():
            batch_embeddings = clip_model.encode_text(tokens).float().cpu()

        # Store
        for j, caption in enumerate(batch_captions):
            embeddings[caption] = batch_embeddings[j]

    return embeddings


def process_dataset(dataset_name, data_root, clip_model, device, batch_size):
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
        embeddings = encode_captions_batch(clip_model, captions, device, batch_size)

        # Save embeddings
        output_path = os.path.join(data_root, f'clip_features_{text_type}.pt')
        torch.save(embeddings, output_path)
        print(f'  Saved CLIP features to {output_path}')
        print(f'  File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB')


def main():
    args = parse_args()

    # Check device
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA not available, falling back to CPU')
        args.device = 'cpu'

    # Load CLIP model
    clip_model = load_clip_model(args.clip_version, args.device)

    # Dataset roots
    dataset_roots = {
        'grab': 'dataset/GRAB_HANDS',
        'hot3d': 'dataset/HOT3D_HANDS',
    }

    # Process each dataset
    for dataset_name in args.datasets:
        if dataset_name in dataset_roots:
            data_root = dataset_roots[dataset_name]
            process_dataset(dataset_name, data_root, clip_model, args.device, args.batch_size)

    print('\nDone! CLIP features have been preprocessed.')
    print('To use precomputed features during training, add --use_precomputed_clip to your training command.')


if __name__ == '__main__':
    main()
