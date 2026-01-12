"""
Prepare EgoDex dataset for training.

This script:
1. Links representation files from preprocessed EgoDex data
2. Creates train split (all data for training, no test split)
3. Computes Mean/Std statistics for grasp, full, and interaction representations
4. Creates text files with POS tags
5. Creates file_names.txt mapping
6. Generates BPS encodings from mesh files using bps_torch

Usage:
    python -m prepare.prepare_egodex_for_training \
        --egodex_root /mnt/data_02/egodex_processed/part2 \
        --task basic_pick_place

After running this script, run text features preprocessing:
    python -m prepare.preprocess_text_features --datasets egodex
"""

import os
import json
import re
import argparse
import numpy as np
import torch
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm


def normalize_object_name(name: str) -> str:
    """Normalize object name for consistent BPS encoding lookup."""
    name = name.lower().strip()
    # Remove color/size/material adjectives
    remove_patterns = [
        r'\b(red|blue|green|yellow|white|black|orange|purple|pink|brown|gray|grey|silver|golden)\b',
        r'\b(small|medium|large|big|tiny|huge)\b',
        r'\b(wooden|plastic|metal|glass|rubber|ceramic)\b',
        r'\b(the|a|an)\b',
    ]
    for pattern in remove_patterns:
        name = re.sub(pattern, '', name)
    return ' '.join(name.split())


def extract_object_from_json(json_path: Path) -> str:
    """Extract primary object name from separating_idcs JSON."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Try object_attr first
    object_attr = data.get('object_attr', '')
    if object_attr:
        parts = object_attr.split(',')
        for part in parts:
            if part.strip().startswith('object:'):
                obj_name = part.strip().replace('object:', '').strip()
                return normalize_object_name(obj_name)

    # Fallback to llm_objects
    if 'llm_objects' in data and data['llm_objects']:
        for obj in data['llm_objects']:
            normalized = normalize_object_name(obj)
            if normalized and normalized not in ['table', 'tray']:
                return normalized
        return normalize_object_name(data['llm_objects'][0])

    return 'unknown'


def get_object_to_sequences(sep_idx_dir: Path, repr_dir: Path) -> dict:
    """Get mapping from object name to list of sequence IDs."""
    # Only include sequences that have representation files
    repr_files = set(f.stem for f in repr_dir.glob('*.npy'))

    object_to_seqs = defaultdict(list)

    for f in sep_idx_dir.glob('*.json'):
        seq_id = f.stem
        if seq_id in repr_files:
            obj_name = extract_object_from_json(f)
            object_to_seqs[obj_name].append(seq_id)

    return dict(object_to_seqs)


def compute_statistics(motion_dir: Path, seq_ids: list) -> tuple:
    """Compute mean and std for a set of sequences."""
    all_data = []

    for seq_id in tqdm(seq_ids, desc='Loading motions'):
        motion_path = motion_dir / f'{seq_id}.npy'
        if motion_path.exists():
            data = np.load(motion_path)
            all_data.append(data)

    if not all_data:
        raise ValueError(f"No motion data found in {motion_dir}!")

    all_frames = np.concatenate(all_data, axis=0)

    mean = np.mean(all_frames, axis=0)
    std = np.std(all_frames, axis=0)

    # Avoid division by zero
    std[std < 1e-8] = 1.0

    print(f'  Total frames: {len(all_frames)}')
    print(f'  Feature dim: {mean.shape[0]}')

    return mean.astype(np.float32), std.astype(np.float32)


def extract_grasp_text(full_text: str) -> str:
    """Extract grasp-only description from full pick-and-place text.

    Converts "Pick up X from Y and place it in Z" to "Pick up X from Y."
    Keeps the source location but removes the placement part.
    """
    full_lower = full_text.lower().strip()

    # Pattern: "pick up ... from ... and place/put ..."
    # Extract everything before "and place" or "and put"
    match = re.search(r'^(.*?)\s+and\s+(?:place|put)\s', full_lower, re.IGNORECASE)
    if match:
        grasp_part = match.group(1).strip()
        # Capitalize first letter and add period
        grasp_text = grasp_part[0].upper() + grasp_part[1:] + '.'
        return grasp_text

    # If no "and place/put" found, try to find just the "pick up ... from ..." part
    match = re.search(r'^(pick up .+? from .+?)(?:\s+with|\s*\.|\s*$)', full_lower, re.IGNORECASE)
    if match:
        grasp_part = match.group(1).strip()
        grasp_text = grasp_part[0].upper() + grasp_part[1:] + '.'
        return grasp_text

    # Fallback: return original text with period
    text = full_text.strip()
    if not text.endswith('.'):
        text += '.'
    return text


def create_text_files_grasp(sep_idx_dir: Path, text_dir: Path, seq_ids: list, use_llm: bool = True):
    """Create text files with POS tags for grasp-only descriptions (pick up X from Y)."""
    import spacy
    nlp = spacy.load('en_core_web_sm')

    text_dir.mkdir(parents=True, exist_ok=True)

    pos_map = {
        'NOUN': 'NOUN', 'VERB': 'VERB', 'ADJ': 'ADJ', 'ADV': 'ADV',
        'DET': 'DET', 'ADP': 'ADP', 'PRON': 'PRON', 'CONJ': 'CONJ',
        'CCONJ': 'CONJ', 'SCONJ': 'CONJ', 'PROPN': 'NOUN', 'NUM': 'NUM',
        'PUNCT': 'PUNCT', 'PART': 'PART', 'INTJ': 'INTJ', 'SYM': 'SYM', 'X': 'X',
    }

    for seq_id in tqdm(seq_ids, desc='Creating texts_grasp'):
        json_path = sep_idx_dir / f'{seq_id}.json'
        if not json_path.exists():
            continue

        with open(json_path, 'r') as f:
            data = json.load(f)

        # Get full text description
        if use_llm and data.get('llm_description'):
            full_text = data['llm_description']
        else:
            full_text = data.get('description', 'pick up an object')

        # Extract grasp part (pick up X from Y)
        text = extract_grasp_text(full_text)

        # Generate POS tags
        doc = nlp(text.lower())
        tokens = [f"{token.text}/{pos_map.get(token.pos_, 'OTHER')}" for token in doc]
        pos_tagged = ' '.join(tokens)

        # Write text file (format: text#POS_tagged#start#end)
        with open(text_dir / f'{seq_id}.txt', 'w') as f:
            f.write(f"{text}#{pos_tagged}#0.0#0.0")


def create_text_files_detailed(sep_idx_dir: Path, text_dir: Path, seq_ids: list, use_llm: bool = True):
    """Create text files with POS tags for full detailed descriptions."""
    import spacy
    nlp = spacy.load('en_core_web_sm')

    text_dir.mkdir(parents=True, exist_ok=True)

    pos_map = {
        'NOUN': 'NOUN', 'VERB': 'VERB', 'ADJ': 'ADJ', 'ADV': 'ADV',
        'DET': 'DET', 'ADP': 'ADP', 'PRON': 'PRON', 'CONJ': 'CONJ',
        'CCONJ': 'CONJ', 'SCONJ': 'CONJ', 'PROPN': 'NOUN', 'NUM': 'NUM',
        'PUNCT': 'PUNCT', 'PART': 'PART', 'INTJ': 'INTJ', 'SYM': 'SYM', 'X': 'X',
    }

    for seq_id in tqdm(seq_ids, desc='Creating texts_detailed'):
        json_path = sep_idx_dir / f'{seq_id}.json'
        if not json_path.exists():
            continue

        with open(json_path, 'r') as f:
            data = json.load(f)

        # Get full text description
        if use_llm and data.get('llm_description'):
            text = data['llm_description']
        else:
            text = data.get('description', 'pick up an object')

        text = text.strip()
        if not text.endswith('.'):
            text += '.'

        # Generate POS tags
        doc = nlp(text.lower())
        tokens = [f"{token.text}/{pos_map.get(token.pos_, 'OTHER')}" for token in doc]
        pos_tagged = ' '.join(tokens)

        # Write text file (format: text#POS_tagged#start#end)
        with open(text_dir / f'{seq_id}.txt', 'w') as f:
            f.write(f"{text}#{pos_tagged}#0.0#0.0")


def create_file_names(sep_idx_dir: Path, output_file: Path, seq_ids: list):
    """Create file_names.txt mapping ID to original sequence name."""
    lines = []

    for seq_id in tqdm(seq_ids, desc='Creating file names'):
        json_path = sep_idx_dir / f'{seq_id}.json'
        if not json_path.exists():
            continue

        with open(json_path, 'r') as f:
            data = json.load(f)

        seq_name = data.get('sequence_name', f"{data.get('sequence', 'unknown')}_{seq_id}")
        lines.append(f"{seq_id},{seq_name}")

    with open(output_file, 'w') as f:
        f.write('\n'.join(sorted(lines)))

    print(f"  Written: {output_file} ({len(lines)} entries)")


def create_bps_encoding(mesh_dir: Path, output_dir: Path, object_to_seqs: dict,
                        bps_basis_path: str = None, device: str = 'cuda'):
    """Generate BPS encodings from mesh files using bps_torch."""
    import trimesh
    from bps_torch.bps import bps_torch as BPS
    from bps_torch.tools import sample_sphere_uniform

    n_basis = 1024

    # Load or create basis points
    if bps_basis_path and Path(bps_basis_path).exists():
        print(f"Loading basis points from {bps_basis_path}")
        data = torch.load(bps_basis_path, map_location='cpu')
        basis_points = data['obj'].numpy() if isinstance(data['obj'], torch.Tensor) else data['obj']
    else:
        print("Creating new basis points")
        basis_points = sample_sphere_uniform(n_points=n_basis, radius=1.0).reshape(1, -1, 3)
        basis_points = basis_points.cpu().numpy()

    # Save basis points
    bps_dict = {
        'obj': torch.from_numpy(basis_points).float(),
        'sbj': torch.from_numpy(basis_points).float(),
        'rh': torch.from_numpy(basis_points).float(),
        'hd': torch.from_numpy(basis_points).float(),
    }
    torch.save(bps_dict, output_dir / 'bps.pt')
    print(f"  Saved: {output_dir / 'bps.pt'}")

    # Compute BPS for each object
    bps = BPS()
    bps_enc = {}
    bps_enc_mirrored = {}

    for obj_name, sequences in tqdm(object_to_seqs.items(), desc='Computing BPS'):
        seq_id = sequences[0]  # Use first sequence as representative
        mesh_file = mesh_dir / f'{seq_id}_mesh_world.ply'

        if not mesh_file.exists():
            print(f"  Warning: mesh not found for {obj_name}: {mesh_file}")
            bps_enc[obj_name] = torch.zeros(1, n_basis, 3)
            bps_enc_mirrored[obj_name] = torch.zeros(1, n_basis, 3)
            continue

        try:
            # Load mesh
            mesh = trimesh.load_mesh(str(mesh_file), process=True)
            if not isinstance(mesh, trimesh.Trimesh):
                if hasattr(mesh, 'geometry') and len(mesh.geometry) > 0:
                    mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
                else:
                    raise ValueError(f"Unsupported mesh: {mesh_file}")

            # Center vertices
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            verts_centered = verts - mesh.centroid

            # Compute BPS deltas
            x = torch.from_numpy(verts_centered[None]).float().to(device)
            basis = torch.from_numpy(basis_points).float().to(device)
            deltas = bps.encode(x=x, feature_type=['deltas'], custom_basis=basis)['deltas']
            deltas = deltas.detach().cpu()

            bps_enc[obj_name] = deltas

            # Mirrored version
            mirrored = deltas.clone()
            mirrored[..., 0] = -mirrored[..., 0]
            bps_enc_mirrored[obj_name] = mirrored

        except Exception as e:
            print(f"  Error for {obj_name}: {e}")
            bps_enc[obj_name] = torch.zeros(1, n_basis, 3)
            bps_enc_mirrored[obj_name] = torch.zeros(1, n_basis, 3)

    # Add placeholder for unknown objects
    bps_enc['egodex_placeholder'] = torch.zeros(1, n_basis, 3)
    bps_enc_mirrored['egodex_placeholder'] = torch.zeros(1, n_basis, 3)

    # Save BPS encodings
    np.save(output_dir / 'bps_enc.npy', bps_enc, allow_pickle=True)
    np.save(output_dir / 'bps_enc_mirrored.npy', bps_enc_mirrored, allow_pickle=True)

    print(f"  Saved: {output_dir / 'bps_enc.npy'} ({len(bps_enc)} objects)")


def main():
    parser = argparse.ArgumentParser(description='Prepare EgoDex dataset for training')
    parser.add_argument('--egodex_root', type=str, required=True,
                        help='Root of preprocessed EgoDex data')
    parser.add_argument('--out_root', type=str, default='dataset/EGODEX_HANDS',
                        help='Output directory')
    parser.add_argument('--task', type=str, default='basic_pick_place',
                        help='Task name to prepare')
    parser.add_argument('--bps_basis_path', type=str, default='dataset/GRAB_HANDS/bps.pt',
                        help='Path to BPS basis points')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--skip_link', action='store_true',
                        help='Skip linking representation files')
    args = parser.parse_args()

    egodex_root = Path(args.egodex_root)
    out_root = Path(args.out_root)
    task = args.task

    # Source directories
    grasp_repr_src = egodex_root / 'diffh2o_representation_grasp' / task
    full_repr_src = egodex_root / 'diffh2o_representation_full' / task
    sep_idx_dir = egodex_root / 'separating_idcs' / task
    mesh_dir = egodex_root / 'meshes_pointmap' / task

    # Verify source directories
    if not grasp_repr_src.exists():
        raise ValueError(f"Grasp representation not found: {grasp_repr_src}")
    if not sep_idx_dir.exists():
        raise ValueError(f"Separating indices not found: {sep_idx_dir}")
    if not full_repr_src.exists():
        print(f"Warning: Full representation not found: {full_repr_src}")
        print("  Run create_full_representation_egodex.py first to generate *_corrected.npy files")

    # Output directories
    out_root.mkdir(parents=True, exist_ok=True)
    grasp_out = out_root / 'diffh2o_representation_grasp'
    grasp_out.mkdir(exist_ok=True)
    full_out = out_root / 'diffh2o_representation_full'
    full_out.mkdir(exist_ok=True)

    # Link representation files (*_corrected.npy -> *.npy for both grasp and full)
    if not args.skip_link:
        print("Linking representation files...")

        # Link grasp representation files (*_corrected.npy -> *.npy)
        if grasp_repr_src.exists():
            grasp_corrected_files = list(grasp_repr_src.glob('*_corrected.npy'))
            for src_file in tqdm(grasp_corrected_files, desc='Linking grasp'):
                # Remove _corrected suffix for destination name
                seq_id = src_file.stem.replace('_corrected', '')
                dst_file = grasp_out / f'{seq_id}.npy'
                if not dst_file.exists():
                    os.symlink(src_file.absolute(), dst_file)
            print(f"  Linked {len(grasp_corrected_files)} grasp representation files")

        # Link full representation files (*_corrected.npy -> *.npy)
        if full_repr_src.exists():
            full_corrected_files = list(full_repr_src.glob('*_corrected.npy'))
            for src_file in tqdm(full_corrected_files, desc='Linking full'):
                # Remove _corrected suffix for destination name
                seq_id = src_file.stem.replace('_corrected', '')
                dst_file = full_out / f'{seq_id}.npy'
                if not dst_file.exists():
                    os.symlink(src_file.absolute(), dst_file)
            print(f"  Linked {len(full_corrected_files)} full representation files")
        print()

    # Get object to sequences mapping
    print("Extracting object information...")
    object_to_seqs = get_object_to_sequences(sep_idx_dir, grasp_out)
    print(f"Found {len(object_to_seqs)} unique objects")
    for obj, seqs in sorted(object_to_seqs.items(), key=lambda x: -len(x[1]))[:10]:
        print(f"  {obj}: {len(seqs)} sequences")
    print()

    # Get all sequence IDs
    all_seqs = sorted([seq for seqs in object_to_seqs.values() for seq in seqs])
    total_seqs = len(all_seqs)

    print("=" * 60)
    print("EgoDex Dataset Preparation")
    print("=" * 60)
    print(f"Total sequences: {total_seqs}")
    print(f"Total objects: {len(object_to_seqs)}")
    print(f"All data used for training (no test split)")
    print()

    # Write split files
    print("Writing split files...")
    train_file = out_root / 'train_objects_unseen.txt'
    test_file = out_root / 'test_objects_unseen.txt'

    with open(train_file, 'w') as f:
        f.write('\n'.join(all_seqs))
    print(f"  Written: {train_file} ({total_seqs} sequences)")

    with open(test_file, 'w') as f:
        f.write('')  # Empty test set
    print(f"  Written: {test_file} (empty)")
    print()

    # Compute statistics for grasp representation
    print("Computing statistics for grasp...")
    mean, std = compute_statistics(grasp_out, all_seqs)

    mean_file = out_root / 'Mean_egodex_grasp.npy'
    std_file = out_root / 'Std_egodex_grasp.npy'

    np.save(mean_file, mean)
    np.save(std_file, std)

    print(f"  Saved: {mean_file}")
    print(f"  Saved: {std_file}")
    print()

    # Compute statistics for full representation
    # Get sequences that have full representation files
    full_seqs = [seq for seq in all_seqs if (full_out / f'{seq}.npy').exists()]
    if full_seqs:
        print(f"Computing statistics for full ({len(full_seqs)} sequences)...")
        mean_full, std_full = compute_statistics(full_out, full_seqs)

        mean_full_file = out_root / 'Mean_egodex_full.npy'
        std_full_file = out_root / 'Std_egodex_full.npy'

        np.save(mean_full_file, mean_full)
        np.save(std_full_file, std_full)

        print(f"  Saved: {mean_full_file}")
        print(f"  Saved: {std_full_file}")
    else:
        print("Skipping full statistics (no full representation files found)")
    print()

    # Create text files
    print("Creating text files...")

    # texts_grasp: "Pick up X from Y." (grasp action with source location)
    text_grasp_dir = out_root / 'texts_grasp'
    create_text_files_grasp(sep_idx_dir, text_grasp_dir, all_seqs)

    # texts_detailed: Full description "Pick up X from Y and place it in Z."
    text_detailed_dir = out_root / 'texts_detailed'
    create_text_files_detailed(sep_idx_dir, text_detailed_dir, all_seqs)

    # texts_simple: symlink to texts_grasp (for compatibility)
    texts_simple_path = out_root / 'texts_simple'
    if not texts_simple_path.exists():
        texts_simple_path.symlink_to('texts_grasp')
    print()

    # Create file_names.txt
    print("Creating file_names.txt...")
    create_file_names(sep_idx_dir, out_root / 'file_names.txt', all_seqs)
    print()

    # Create BPS encodings
    print("Creating BPS encodings...")
    create_bps_encoding(mesh_dir, out_root, object_to_seqs, args.bps_basis_path, args.device)
    print()

    print("=" * 60)
    print("Done! EgoDex dataset prepared successfully.")
    print("=" * 60)
    print()
    print("Next steps:")
    print("1. Run text features preprocessing:")
    print("   python -m prepare.preprocess_text_features --datasets egodex")
    print()
    print("2. Update get_opt.py to support 'egodex' dataset")
    print("3. Add EgoDex config entries in configs/card.py and configs/data.py")


if __name__ == '__main__':
    main()
