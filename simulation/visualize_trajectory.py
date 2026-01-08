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


def get_object_mesh_bounds(object_urdf: str):
    """
    Load object mesh and return its local bounding box.

    Returns:
        bounds: (2, 3) array with min and max coordinates in local frame
        None if mesh cannot be loaded
    """
    try:
        import trimesh
    except ImportError:
        print("Warning: trimesh not available, cannot compute mesh bounds")
        return None

    # Find mesh file from URDF directory
    urdf_dir = os.path.dirname(object_urdf)
    obj_name = os.path.splitext(os.path.basename(object_urdf))[0]

    # Try common mesh formats
    for ext in ['.obj', '.ply', '.stl']:
        mesh_path = os.path.join(urdf_dir, f"{obj_name}{ext}")
        if os.path.exists(mesh_path):
            try:
                mesh = trimesh.load(mesh_path)
                return mesh.bounds  # (2, 3): [[min_x, min_y, min_z], [max_x, max_y, max_z]]
            except Exception as e:
                print(f"Warning: Failed to load mesh {mesh_path}: {e}")
                continue

    print(f"Warning: No mesh file found for {obj_name}")
    return None


def visualize_sample(
    motion: np.ndarray,
    right_hand_urdf: str,
    left_hand_urdf: str,
    object_urdf: str,
    playback_speed: float = 1.0,
    loop: bool = True,
    physics_mode: bool = False,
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
        physics_mode: If True, run physics simulation (object has gravity/friction)
                      If False, kinematic playback (object follows trajectory)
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
    world = raisim.World()
    world.setTimeStep(0.0025)  # 2.5ms timestep (matching ArtiGrasp/GraspXL)
    world.setERP(0.0)  # Error Reduction Parameter = 0 (rigid contact)

    # Set material properties (matching ArtiGrasp/GraspXL)
    # Format: setMaterialPairProp(mat1, mat2, friction, restitution, restitution_threshold, ...)
    world.setMaterialPairProp("object", "object", 3.0, 0.0, 0.0)
    world.setMaterialPairProp("object", "finger", 3.0, 0.0, 0.0)
    world.setMaterialPairProp("finger", "finger", 3.0, 0.0, 0.0)
    world.setDefaultMaterial(3.0, 0.0, 0.0)

    # In physics mode, enable gravity in Y-down direction (SceneHOI uses Y-up)
    if physics_mode:
        # SceneHOI uses Y-up, so gravity should be in -Y direction
        world.setGravity([0, -9.81, 0])

        # Calculate ground height from object trajectory and mesh bounds
        obj_pos_data = converted['obj_pos']  # (T, 3)

        # Get object mesh bounds to find the actual lowest point
        mesh_bounds = get_object_mesh_bounds(object_urdf)
        if mesh_bounds is not None:
            # mesh_bounds[0] is min corner, mesh_bounds[0][1] is min Y in local frame
            local_min_y = mesh_bounds[0][1]
            print(f"Object mesh local min Y: {local_min_y:.4f}")
        else:
            # Fallback: estimate object half-height as 5cm
            local_min_y = -0.05
            print(f"Using estimated object local min Y: {local_min_y:.4f}")

        # The object's world lowest point at each frame is: obj_center_y + local_min_y
        # (assuming no rotation affects Y significantly, which is approximate)
        # For more accuracy, we would need to rotate the bounds by object orientation
        obj_world_min_y = np.min(obj_pos_data[:, 1]) + local_min_y

        ground_thickness = 0.01
        ground_y = obj_world_min_y - ground_thickness / 2 - 0.001  # Small gap to avoid penetration
        ground = world.addBox(10.0, ground_thickness, 10.0, 1000.0)  # Large mass for stability
        ground.setPosition(0, ground_y, 0)
        # Fix the ground in place
        ground.setBodyType(raisim.BodyType.STATIC)
        print(f"Added ground plane at Y = {ground_y:.4f} (object world min Y = {obj_world_min_y:.4f})")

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

        # Setup object control mode
        obj.setControlMode(raisim.ControlMode.PD_PLUS_FEEDFORWARD_TORQUE)
        obj_gv_dim = obj.getDOF()
        obj_gc_dim = obj.getGeneralizedCoordinateDim()

        if physics_mode:
            # In physics mode: object is free to move under physics
            # Use small PD gains to allow natural physics behavior
            obj_pgain = np.zeros(obj_gv_dim)
            obj_dgain = np.zeros(obj_gv_dim)
            obj.setPdGains(obj_pgain, obj_dgain)
            obj.setGeneralizedForce(np.zeros(obj_gv_dim))
            print(f"Physics mode: Object has gravity and friction (mass from URDF)")
        else:
            # In kinematic mode: zero gains for manual position control
            obj_pgain = np.zeros(obj_gv_dim)
            obj_dgain = np.zeros(obj_gv_dim)
            obj.setPdGains(obj_pgain, obj_dgain)
            obj.setGeneralizedForce(np.zeros(obj_gv_dim))
            print(f"Kinematic mode: Object follows trajectory")

        print(f"Object GC dim: {obj_gc_dim}, DOF: {obj_gv_dim}")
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
    # Full generalized coordinates: [pos(3), euler/axis_angle(3), joints(45)] = 51 dims
    right_euler_full = converted['right_hand_euler']  # (T, 51)
    left_euler_full = converted['left_hand_euler']    # (T, 51)

    # Object rotation matrix for kinematic control
    obj_rot_mat = converted['obj_rot_mat']  # (T, 3, 3)

    # Get DOF for joint coordinates (should be 51 for MANO URDF)
    # MANO URDF structure: [pos_x, pos_y, pos_z, rot_x, rot_y, rot_z, joints(45)]
    gv_dim = 51  # DOF same as gc_dim for MANO

    print(f"Right hand euler full shape: {right_euler_full.shape}")
    print(f"Left hand euler full shape: {left_euler_full.shape}")
    print(f"Object pos shape: {converted['obj_pos'].shape}")

    # Setup PD gains for hands in physics mode (matching ArtiGrasp)
    # P gain: stiffness of the "spring" pulling toward target
    # D gain: damping to prevent oscillation
    # Need high P gain to overcome gravity and maintain position
    if physics_mode:
        hand_pgain = np.zeros(gv_dim, dtype=np.float64)
        hand_dgain = np.zeros(gv_dim, dtype=np.float64)
        # Base position (first 3 DOF): P=1000, D=10.0 (very high to resist gravity)
        hand_pgain[:3] = 1000.0
        hand_dgain[:3] = 10.0
        # Base rotation (DOF 3-6): P=1000, D=10.0
        hand_pgain[3:6] = 1000.0
        hand_dgain[3:6] = 10.0
        # Finger joints (DOF 6-51): P=100, D=1.0 (strong enough to grip)
        hand_pgain[6:] = 100.0
        hand_dgain[6:] = 1.0

        if right_hand is not None:
            right_hand.setPdGains(hand_pgain, hand_dgain)
            right_hand.setGeneralizedForce(np.zeros(gv_dim, dtype=np.float64))
            print(f"Right hand PD gains: P_base={hand_pgain[0]:.1f}, D_base={hand_dgain[0]:.2f}, P_finger={hand_pgain[6]:.1f}, D_finger={hand_dgain[6]:.2f}")

        if left_hand is not None:
            left_hand.setPdGains(hand_pgain, hand_dgain)
            left_hand.setGeneralizedForce(np.zeros(gv_dim, dtype=np.float64))
            print(f"Left hand PD gains: P_base={hand_pgain[0]:.1f}, D_base={hand_dgain[0]:.2f}, P_finger={hand_pgain[6]:.1f}, D_finger={hand_dgain[6]:.2f}")

    try:
        iteration = 0
        while True:
            iteration += 1
            print(f"Playback iteration {iteration}")

            # Helper function to set hand PD target (for physics mode)
            def set_hand_pd_target(hand, gc_target):
                """Set PD target for hand - hand will generate forces to reach this target."""
                if hand is None:
                    return
                # Target velocity is zero (we want to reach and hold the target)
                gv_target = np.zeros(gv_dim, dtype=np.float64)
                # Set PD target - hand will generate forces to reach this target
                hand.setPdTarget(gc_target.astype(np.float64), gv_target)

            # Helper function to set hand state kinematically (for non-physics mode)
            def set_hand_state_kinematic(hand, gc_full):
                """Directly set hand position using generalized coordinates.

                IMPORTANT: Use setGeneralizedCoordinate instead of setBasePos/setBaseOrientation
                to avoid segfault when transitioning to PD control.
                ArtiGrasp always uses setGeneralizedCoordinate, never setBasePos during simulation.
                """
                if hand is None:
                    return
                # Set full generalized coordinates [pos(3), euler(3), joints(45)]
                hand.setGeneralizedCoordinate(gc_full.astype(np.float64))
                # Set zero velocity to prevent physics instability
                hand.setGeneralizedVelocity(np.zeros(gv_dim, dtype=np.float64))

            # Helper function to set object state (matching GraspXL approach)
            def set_object_state(obj_system, pos, rot_mat):
                if obj_system is None:
                    return
                if not hasattr(obj_system, 'setBasePos'):
                    # Fallback for simple objects (Box, etc.)
                    return
                # Only use setBasePos and setBaseOrientation
                # Do NOT call setGeneralizedCoordinate as it will override the base pose
                obj_system.setBasePos(pos.astype(np.float64))
                obj_system.setBaseOrientation(rot_mat.astype(np.float64))

            # Release frame: frame 50 is start of interaction phase
            # Frame 0-49: grasp phase (kinematic control for precise positioning)
            # Frame 50+: interaction phase (PD control for physics interaction)
            release_frame = 75
            physics_released = False

            if physics_mode:
                print(f"Physics will be enabled at frame {release_frame}/{T}")
                print(f"  Frame 0-{release_frame-1}: Kinematic control (precise grasp positioning)")
                print(f"  Frame {release_frame}+: PD control (physics interaction)")

            # Set initial state (always kinematic for frame 0)
            set_hand_state_kinematic(right_hand, right_euler_full[0])
            set_hand_state_kinematic(left_hand, left_euler_full[0])
            set_object_state(obj, converted['obj_pos'][0], obj_rot_mat[0])

            for t in range(T):
                if physics_mode:
                    if t < release_frame:
                        # Grasp phase: kinematic control for both hands and object
                        # Hands precisely follow trajectory to reach grasp position
                        set_hand_state_kinematic(right_hand, right_euler_full[t])
                        set_hand_state_kinematic(left_hand, left_euler_full[t])
                        # Object follows trajectory
                        set_object_state(obj, converted['obj_pos'][t], obj_rot_mat[t])
                        if obj is not None:
                            obj.setGeneralizedVelocity(np.zeros(obj.getDOF(), dtype=np.float64))
                        # No physics integration in grasp phase
                        time.sleep(control_dt / playback_speed)
                    else:
                        # Interaction phase: PD control for hands, physics for object
                        if not physics_released:
                            # Switch to PD control at release frame
                            physics_released = True
                            print(f"Frame {t}: Switching to PD control for physics interaction")
                            # Keep current state - just set velocity to zero
                            # The hand position was set by kinematic control in previous frame
                            # Don't call setGeneralizedCoordinate here as it may change position
                            if right_hand is not None:
                                right_hand.setGeneralizedVelocity(np.zeros(gv_dim, dtype=np.float64))
                            if left_hand is not None:
                                left_hand.setGeneralizedVelocity(np.zeros(gv_dim, dtype=np.float64))
                            # Set initial PD target to current trajectory position
                            # This ensures PD control tries to maintain current position
                            set_hand_pd_target(right_hand, right_euler_full[t])
                            set_hand_pd_target(left_hand, left_euler_full[t])

                        # Set PD target - hands will generate forces to reach trajectory target
                        set_hand_pd_target(right_hand, right_euler_full[t])
                        set_hand_pd_target(left_hand, left_euler_full[t])

                        # Run physics integration steps
                        num_steps = int(control_dt / world.getTimeStep())
                        try:
                            for _ in range(num_steps):
                                world.integrate()
                        except Exception as e:
                            print(f"Physics integration error at frame {t}: {e}")
                        # Real-time sync for visualization
                        time.sleep(control_dt / playback_speed)
                else:
                    # Pure kinematic mode: everything follows trajectory
                    set_hand_state_kinematic(right_hand, right_euler_full[t])
                    set_hand_state_kinematic(left_hand, left_euler_full[t])
                    set_object_state(obj, converted['obj_pos'][t], obj_rot_mat[t])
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
    # Kinematic playback: object follows trajectory (default)
    python -m simulation.visualize_trajectory \\
        --sample_path save/xxx/results_test_objects_unseen.npy \\
        --sample_idx 0 \\
        --speed 0.5

    # Physics simulation: object has gravity/friction
    # Tests if hands can actually grasp and lift the object
    python -m simulation.visualize_trajectory \\
        --sample_path save/xxx/results_test_objects_unseen.npy \\
        --sample_idx 0 \\
        --physics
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
    parser.add_argument('--physics', action='store_true',
                        help='Enable physics simulation (object has gravity/friction)')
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
    print(f"Physics mode: {args.physics}")
    print()

    visualize_sample(
        motion=motion,
        right_hand_urdf=args.right_hand_urdf,
        left_hand_urdf=args.left_hand_urdf,
        object_urdf=object_urdf,
        playback_speed=args.speed,
        loop=not args.no_loop,
        physics_mode=args.physics,
    )


if __name__ == "__main__":
    main()
