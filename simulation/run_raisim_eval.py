# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Main script to run RaiSim-based grasp evaluation.

This script evaluates generated trajectories using physics simulation
to measure grasp success rates.

Usage:
    python -m simulation.run_raisim_eval \
        --sample_path save/xxx/results_*.npy \
        --mode kinematic
"""
import argparse
import os
import numpy as np
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate grasp success using RaiSim physics simulation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Evaluate all samples with kinematic replay
    python -m simulation.run_raisim_eval \\
        --sample_path save/diffh2o_full_detailed/samples_xxx/results_test_objects_unseen.npy

    # Evaluate first 50 samples with visualization
    python -m simulation.run_raisim_eval \\
        --sample_path save/xxx/results_*.npy \\
        --max_samples 50 \\
        --visualize

    # Use PD control tracking mode
    python -m simulation.run_raisim_eval \\
        --sample_path save/xxx/results_*.npy \\
        --mode pd_tracking
        """
    )
    parser.add_argument('--sample_path', type=str, required=True,
                        help='Path to results_*.npy file')
    parser.add_argument('--object_urdfs', type=str, default='assets/object_urdfs',
                        help='Directory containing object URDFs')
    parser.add_argument('--hand_urdf', type=str,
                        default='related_work/GraspXL/rsc/mano_double/rhand_mano_low_mass.urdf',
                        help='Path to hand URDF')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: same as sample_path)')
    parser.add_argument('--mode', type=str, default='kinematic',
                        choices=['kinematic', 'pd_tracking'],
                        help='Evaluation mode')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to evaluate')
    parser.add_argument('--visualize', action='store_true',
                        help='Enable visualization for first sample')
    args = parser.parse_args()

    # Verify input file exists
    if not os.path.exists(args.sample_path):
        print(f"Error: Sample file not found: {args.sample_path}")
        return

    # Setup output path
    if args.output_dir is None:
        args.output_dir = os.path.dirname(args.sample_path)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(
        args.output_dir,
        f"raisim_eval_{timestamp}.npy"
    )

    print("=" * 60)
    print("RAISIM GRASP EVALUATION")
    print("=" * 60)
    print(f"Sample path: {args.sample_path}")
    print(f"Object URDFs: {args.object_urdfs}")
    print(f"Hand URDF: {args.hand_urdf}")
    print(f"Mode: {args.mode}")
    print(f"Max samples: {args.max_samples or 'all'}")
    print(f"Output: {output_path}")
    print("=" * 60)

    # Check if URDFs exist
    if not os.path.exists(args.object_urdfs):
        print(f"\nWarning: Object URDFs directory not found: {args.object_urdfs}")
        print("Run 'python -m simulation.create_object_urdf' first to generate URDFs")
        print("Continuing with placeholder evaluation...\n")

    if not os.path.exists(args.hand_urdf):
        print(f"\nWarning: Hand URDF not found: {args.hand_urdf}")
        print("Continuing with placeholder evaluation...\n")

    # Run evaluation
    from simulation.raisim_evaluator import evaluate_samples

    results = evaluate_samples(
        sample_path=args.sample_path,
        object_urdfs_dir=args.object_urdfs,
        hand_urdf=args.hand_urdf,
        output_path=output_path,
        max_samples=args.max_samples,
        visualize=args.visualize,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total samples: {results['total_samples']}")
    print(f"Success count: {results['success_count']}")
    print(f"Contact count: {results['contact_count']}")
    print(f"Success rate: {results['success_rate']:.2%}")
    print(f"Contact rate: {results['contact_rate']:.2%}")
    print("=" * 60)
    print(f"Results saved to: {output_path}")
    print("=" * 60)

    # Print per-object statistics if available
    if 'detailed_results' in results:
        from collections import defaultdict
        obj_stats = defaultdict(lambda: {'total': 0, 'success': 0})

        for r in results['detailed_results']:
            obj_name = r.get('object_name', 'unknown')
            obj_stats[obj_name]['total'] += 1
            if r.get('lift_success', False):
                obj_stats[obj_name]['success'] += 1

        if len(obj_stats) > 1:
            print("\nPer-object statistics:")
            print("-" * 40)
            for obj_name, stats in sorted(obj_stats.items()):
                rate = stats['success'] / stats['total'] if stats['total'] > 0 else 0
                print(f"  {obj_name}: {stats['success']}/{stats['total']} ({rate:.1%})")


if __name__ == "__main__":
    main()
