# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Visualize trajectories in RaiSim with real-time 3D rendering.

This script provides tools to visualize generated hand-object interaction
trajectories using RaiSimUnity.

Usage:
    python -m simulation.visualize_trajectory \
        --sample_path save/xxx/results_*.npy \
        --sample_idx 0 \
        --speed 0.5
"""
import argparse
import os
import sys
import time
import numpy as np

# Add RaiSim library to path for Python bindings
RAISIM_LIB_PATH = os.path.join(os.path.dirname(__file__), '../related_work/GraspXL/raisim/linux/lib')
if os.path.exists(RAISIM_LIB_PATH):
    sys.path.insert(0, RAISIM_LIB_PATH)


def visualize_sample(
    motion: np.ndarray,
    right_hand_urdf: str,
    left_hand_urdf: str,
    object_urdf: str,
    playback_speed: float = 1.0,
    loop: bool = True,
):
    """
    Visualize a single motion trajectory in RaiSim with both hands.

    Args:
        motion: (T, 117) motion data in SceneHOI format
        right_hand_urdf: Path to right hand URDF
        left_hand_urdf: Path to left hand URDF
        object_urdf: Path to object URDF
        playback_speed: Speed multiplier (1.0 = real-time, 0.5 = half speed)
        loop: Whether to loop the playback
    """
    try:
        import raisimpy as raisim
    except ImportError:
        print("Error: raisimpy not available")
        print("Please install RaiSim Python bindings")
        return

    from simulation.raisim_converter import SceneHOIToRaiSimConverter

    # Convert motion
    converter = SceneHOIToRaiSimConverter()
    converted = converter.convert_motion(motion)

    print(f"Motion length: {motion.shape[0]} frames")
    print(f"Right hand gc shape: {converted['right_hand_euler'].shape}")
    print(f"Left hand gc shape: {converted['left_hand_euler'].shape}")

    # Setup world
    # Note: We do NOT add ground plane because SceneHOI uses Y-up coordinates
    # while RaiSim uses Z-up. For kinematic playback, ground is not needed.
    world = raisim.World()
    world.setTimeStep(0.0025)
    # world.addGround()  # Disabled: causes objects to appear below floor in Y-up data

    # Set material properties (still useful if physics is enabled later)
    world.setMaterialPairProp("object", "finger", 3.0, 0.0, 0.0, 3.0, 0.1)

    # Save current directory
    original_cwd = os.getcwd()

    # Add right hand (need to be in URDF directory for relative mesh paths)
    right_hand = None
    if os.path.exists(right_hand_urdf):
        right_hand_urdf_abs = os.path.abspath(right_hand_urdf)
        right_hand_urdf_dir = os.path.dirname(right_hand_urdf_abs)
        os.chdir(right_hand_urdf_dir)
        right_hand = world.addArticulatedSystem(right_hand_urdf_abs)
        right_hand.setControlMode(raisim.ControlMode.PD_PLUS_FEEDFORWARD_TORQUE)
        os.chdir(original_cwd)
        print(f"Loaded right hand from: {right_hand_urdf}")
    else:
        print(f"Warning: Right hand URDF not found: {right_hand_urdf}")

    # Add left hand
    left_hand = None
    if os.path.exists(left_hand_urdf):
        left_hand_urdf_abs = os.path.abspath(left_hand_urdf)
        left_hand_urdf_dir = os.path.dirname(left_hand_urdf_abs)
        os.chdir(left_hand_urdf_dir)
        left_hand = world.addArticulatedSystem(left_hand_urdf_abs)
        left_hand.setControlMode(raisim.ControlMode.PD_PLUS_FEEDFORWARD_TORQUE)
        os.chdir(original_cwd)
        print(f"Loaded left hand from: {left_hand_urdf}")
    else:
        print(f"Warning: Left hand URDF not found: {left_hand_urdf}")

    # Add object
    obj = None
    if os.path.exists(object_urdf):
        object_urdf_abs = os.path.abspath(object_urdf)
        object_urdf_dir = os.path.dirname(object_urdf_abs)
        os.chdir(object_urdf_dir)
        obj = world.addArticulatedSystem(object_urdf_abs)
        os.chdir(original_cwd)
        print(f"Loaded object from: {object_urdf}")
    else:
        # Use a simple box as placeholder
        obj = world.addBox(0.05, 0.05, 0.05, 0.5)
        print(f"Warning: Object URDF not found, using placeholder box")

    # Start visualization server
    server = raisim.RaisimServer(world)
    server.launchServer(8080)

    print("=" * 60)
    print("VISUALIZATION SERVER STARTED")
    print("=" * 60)
    print("1. Download RaiSimUnity from:")
    print("   https://github.com/raisimTech/raisimUnity/releases")
    print("2. Run RaiSimUnity and click 'Connect'")
    print("3. Default address: localhost:8080")
    print("=" * 60)
    print("Controls in RaiSimUnity:")
    print("  Left-click + drag: Rotate camera")
    print("  Right-click + drag: Pan camera")
    print("  Scroll: Zoom in/out")
    print("  Space: Pause/Resume")
    print("=" * 60)
    print("Press Ctrl+C to stop")
    print()

    input("Press Enter when RaiSimUnity is connected...")

    T = motion.shape[0]
    control_dt = 0.01

    # Extract hand data from converted motion
    # Position and rotation are set separately from joint angles
    right_pos = converted['right_hand_euler'][:, :3]      # (T, 3)
    right_rot_mat = converted['right_hand_rot_mat']       # (T, 3, 3)
    right_joints = converted['right_hand_euler'][:, 6:]   # (T, 45)

    left_pos = converted['left_hand_euler'][:, :3]        # (T, 3)
    left_rot_mat = converted['left_hand_rot_mat']         # (T, 3, 3)
    left_joints = converted['left_hand_euler'][:, 6:]     # (T, 45)

    # Object uses quaternion: [pos(3), quat(4)] = 7 dims
    obj_quat = converted['obj_quat']  # (T, 4) in wxyz format

    # Get DOF for joint coordinates (should be 51 for MANO URDF)
    gc_dim = 51  # [pos(3), euler(3), joints(45)]

    print(f"Right hand pos shape: {right_pos.shape}")
    print(f"Right hand joints shape: {right_joints.shape}")
    print(f"Object quat shape: {obj_quat.shape}")

    try:
        iteration = 0
        while True:
            iteration += 1
            print(f"Playback iteration {iteration}")

            # Helper function to set hand state properly
            def set_hand_state(hand, pos, rot_mat, joints):
                if hand is None:
                    return
                # Set base position
                hand.setBasePos(pos.astype(np.float64))
                # Set base orientation using rotation matrix
                hand.setBaseOrientation(rot_mat.astype(np.float64))
                # Set generalized coordinates with zeros for base (pos/rot already set)
                gc = np.zeros(gc_dim, dtype=np.float64)
                gc[6:] = joints  # Only set joint angles
                hand.setGeneralizedCoordinate(gc)

            # Reset to initial state
            set_hand_state(right_hand, right_pos[0], right_rot_mat[0], right_joints[0])
            set_hand_state(left_hand, left_pos[0], left_rot_mat[0], left_joints[0])

            # Object GC: [pos(3), quat(4)] = 7 dims for floating base
            obj_gc_init = np.concatenate([
                converted['obj_pos'][0],
                obj_quat[0],
            ]).astype(np.float64)
            if obj is not None and hasattr(obj, 'setGeneralizedCoordinate'):
                obj.setGeneralizedCoordinate(obj_gc_init)

            for t in range(T):
                # Update hand states
                set_hand_state(right_hand, right_pos[t], right_rot_mat[t], right_joints[t])
                set_hand_state(left_hand, left_pos[t], left_rot_mat[t], left_joints[t])

                # Update object state with quaternion (convert to float64)
                obj_gc = np.concatenate([
                    converted['obj_pos'][t],
                    obj_quat[t],
                ]).astype(np.float64)
                if obj is not None and hasattr(obj, 'setGeneralizedCoordinate'):
                    obj.setGeneralizedCoordinate(obj_gc)

                # Real-time sync (no physics integration, just kinematic playback)
                time.sleep(control_dt / playback_speed)

            print(f"Playback complete ({T} frames)")

            if not loop:
                break

            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\nVisualization stopped")

    server.killServer()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize SceneHOI trajectories in RaiSim',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Visualize first sample at half speed
    python -m simulation.visualize_trajectory \\
        --sample_path save/xxx/results_test_objects_unseen.npy \\
        --sample_idx 0 \\
        --speed 0.5

    # Visualize sample 10 at real-time speed
    python -m simulation.visualize_trajectory \\
        --sample_path save/xxx/results_test_objects_unseen.npy \\
        --sample_idx 10
        """
    )
    parser.add_argument('--sample_path', type=str, required=True,
                        help='Path to results_*.npy file')
    parser.add_argument('--sample_idx', type=int, default=0,
                        help='Sample index to visualize')
    parser.add_argument('--object_urdfs', type=str, default='assets/object_urdfs',
                        help='Directory containing object URDFs')
    parser.add_argument('--right_hand_urdf', type=str,
                        default='related_work/artigrasp/rsc/mano_double/rhand_mano.urdf',
                        help='Path to right hand URDF')
    parser.add_argument('--left_hand_urdf', type=str,
                        default='related_work/artigrasp/rsc/mano_double/lhand_mano.urdf',
                        help='Path to left hand URDF')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='Playback speed (0.5 = half speed, 2.0 = double)')
    parser.add_argument('--no_loop', action='store_true',
                        help='Disable looping playback')
    args = parser.parse_args()

    # Load sample
    print(f"Loading samples from: {args.sample_path}")
    data = np.load(args.sample_path, allow_pickle=True).item()
    motions = data['motion']
    data_ids = data.get('data_id', [])

    print(f"Total samples: {len(motions)}")

    if args.sample_idx >= len(motions):
        print(f"Error: sample_idx {args.sample_idx} >= num_samples {len(motions)}")
        return

    motion = motions[args.sample_idx, 0]  # (T, 117)

    # Get data_id and extract object name
    if args.sample_idx < len(data_ids):
        data_id = data_ids[args.sample_idx]
        from simulation.raisim_converter import SceneHOIToRaiSimConverter
        obj_name = SceneHOIToRaiSimConverter.extract_object_name(data_id)
        print(f"Data ID: {data_id}")
        print(f"Object: {obj_name}")
    else:
        obj_name = "unknown"
        data_id = str(args.sample_idx)

    # Get text description if available
    if 'text' in data and args.sample_idx < len(data['text']):
        print(f"Text: {data['text'][args.sample_idx][:100]}...")

    object_urdf = os.path.join(args.object_urdfs, obj_name, f"{obj_name}.urdf")

    print(f"\nVisualizing sample {args.sample_idx}")
    print(f"Motion shape: {motion.shape}")
    print(f"Right hand URDF: {args.right_hand_urdf}")
    print(f"Left hand URDF: {args.left_hand_urdf}")
    print(f"Object URDF: {object_urdf}")
    print(f"Playback speed: {args.speed}x")
    print()

    visualize_sample(
        motion=motion,
        right_hand_urdf=args.right_hand_urdf,
        left_hand_urdf=args.left_hand_urdf,
        object_urdf=object_urdf,
        playback_speed=args.speed,
        loop=not args.no_loop,
    )


if __name__ == "__main__":
    main()
