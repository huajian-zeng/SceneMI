"""
Unified sampling entry point.
Dispatches to sample_1stage.py or sample_2stage.py based on arguments.
Config is automatically loaded from model_path/args.json.
Supports DDPM, Flow Matching, and FlowMotion (auto-detected from saved args).

Usage:
    # Single-stage sampling (default)
    python -m sample.sample --model_path save/xxx/model.pt

    # Two-stage sampling (when --grasp_model_path is provided)
    python -m sample.sample --model_path save/diffh2o_full/model.pt \\
        --grasp_model_path save/diffh2o_grasp/model.pt --guidance

    # Explicit stage selection
    python -m sample.sample --stage 1stage --model_path save/xxx/model.pt
    python -m sample.sample --stage 2stage --model_path save/xxx/model.pt \\
        --grasp_model_path save/yyy/model.pt

Examples:
    # DDPM sampling
    python -m sample.sample --model_path save/diffh2o_full/model.pt

    # Flow Matching sampling (auto-detected)
    python -m sample.sample --model_path save/diffh2o_ditv3_flow/model.pt

    # FlowMotion sampling (auto-detected, reduced jitter)
    python -m sample.sample --model_path save/diffh2o_ditv3_flowmotion/model.pt

    # With options
    python -m sample.sample --model_path save/xxx/model.pt \\
        --num_samples 16 --guidance_param 2.5 --physics_metrics

For more options, see:
    python -m sample.sample_1stage --help
    python -m sample.sample_2stage --help
"""
import sys
import argparse


def main():
    # Pre-parse to determine which stage to run
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--stage', type=str, default=None,
                        choices=['1stage', '2stage'],
                        help='Explicitly select sampling stage')
    parser.add_argument('--grasp_model_path', type=str, default='',
                        help='Path to grasp model (triggers 2-stage if provided)')
    pre_args, remaining = parser.parse_known_args()

    # Determine stage
    if pre_args.stage:
        stage = pre_args.stage
    elif pre_args.grasp_model_path:
        stage = '2stage'
    else:
        stage = '1stage'

    # Restore sys.argv for the actual script
    sys.argv = [sys.argv[0]] + remaining
    if pre_args.grasp_model_path:
        sys.argv.extend(['--grasp_model_path', pre_args.grasp_model_path])

    # Run appropriate stage
    if stage == '1stage':
        print("##### Running Single-Stage Sampling #####")
        from sample.sample_1stage import main as main_1stage
        main_1stage()
    else:
        print("##### Running Two-Stage Sampling #####")
        from sample.sample_2stage import main as main_2stage
        main_2stage()


if __name__ == "__main__":
    main()
