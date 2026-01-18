"""
Create a simple random split for HOT3D dataset.

The current objects_unseen split is too difficult for baseline models because
train and test sets contain completely different objects. This script creates
a random 80/20 split where all objects appear in both train and test sets.
"""

import os
import random
from collections import defaultdict


def extract_object_name(sequence_id):
    """Extract object name from sequence ID like P0001_550ea2ac_birdhouse_toy_000"""
    parts = sequence_id.split('_')
    # Skip P0001, scene_id (550ea2ac), and trailing number (000)
    # Object name is everything in between
    obj_parts = parts[2:-1]
    return '_'.join(obj_parts)


def main():
    random.seed(42)

    data_root = 'dataset/HOT3D_HANDS'

    # Load all sequences from both existing splits
    train_file = os.path.join(data_root, 'train_objects_unseen.txt')
    test_file = os.path.join(data_root, 'test_objects_unseen.txt')

    all_sequences = []

    with open(train_file, 'r') as f:
        all_sequences.extend([line.strip() for line in f if line.strip()])

    with open(test_file, 'r') as f:
        all_sequences.extend([line.strip() for line in f if line.strip()])

    print(f"Total sequences: {len(all_sequences)}")

    # Analyze object distribution
    object_counts = defaultdict(int)
    for seq in all_sequences:
        obj = extract_object_name(seq)
        object_counts[obj] += 1

    print(f"\nTotal object types: {len(object_counts)}")
    print("\nObject distribution:")
    for obj, count in sorted(object_counts.items(), key=lambda x: -x[1]):
        print(f"  {obj}: {count}")

    # Shuffle and split 80/20
    random.shuffle(all_sequences)
    split_idx = int(len(all_sequences) * 0.8)
    train_sequences = all_sequences[:split_idx]
    test_sequences = all_sequences[split_idx:]

    print(f"\n--- New Random Split ---")
    print(f"Train: {len(train_sequences)} sequences")
    print(f"Test: {len(test_sequences)} sequences")

    # Verify all objects appear in both splits
    train_objects = defaultdict(int)
    test_objects = defaultdict(int)

    for seq in train_sequences:
        obj = extract_object_name(seq)
        train_objects[obj] += 1

    for seq in test_sequences:
        obj = extract_object_name(seq)
        test_objects[obj] += 1

    print(f"\nTrain objects: {len(train_objects)} types")
    print(f"Test objects: {len(test_objects)} types")

    # Check for objects missing in either split
    all_objects = set(object_counts.keys())
    missing_in_train = all_objects - set(train_objects.keys())
    missing_in_test = all_objects - set(test_objects.keys())

    if missing_in_train:
        print(f"\nWarning: Objects missing in train: {missing_in_train}")
    if missing_in_test:
        print(f"\nWarning: Objects missing in test: {missing_in_test}")

    if not missing_in_train and not missing_in_test:
        print("\nAll objects appear in both train and test splits!")

    # Print per-object statistics
    print("\nPer-object split statistics:")
    print(f"{'Object':<25} {'Train':>8} {'Test':>8} {'Total':>8} {'Test%':>8}")
    print("-" * 60)
    for obj in sorted(object_counts.keys()):
        train_cnt = train_objects.get(obj, 0)
        test_cnt = test_objects.get(obj, 0)
        total = train_cnt + test_cnt
        test_pct = test_cnt / total * 100 if total > 0 else 0
        print(f"{obj:<25} {train_cnt:>8} {test_cnt:>8} {total:>8} {test_pct:>7.1f}%")

    # Save new split files
    train_output = os.path.join(data_root, 'train_random.txt')
    test_output = os.path.join(data_root, 'test_random.txt')

    with open(train_output, 'w') as f:
        for seq in sorted(train_sequences):
            f.write(seq + '\n')

    with open(test_output, 'w') as f:
        for seq in sorted(test_sequences):
            f.write(seq + '\n')

    print(f"\nSaved: {train_output}")
    print(f"Saved: {test_output}")
    print("\nDone! To use this split, set split_set='random' in your config.")


if __name__ == '__main__':
    main()
