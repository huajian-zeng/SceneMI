# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
RaiSim-based grasp success evaluator with bimanual hand support.

This module provides tools to evaluate grasp success rates using
physics simulation in RaiSim with both left and right hands.
"""
import os
import sys
import numpy as np
from typing import Dict, List, Optional, Tuple

# Add RaiSim library to path for Python bindings
RAISIM_LIB_PATH = os.path.join(os.path.dirname(__file__), '../related_work/GraspXL/raisim/linux/lib')
if os.path.exists(RAISIM_LIB_PATH):
    sys.path.insert(0, RAISIM_LIB_PATH)
    # Also add to LD_LIBRARY_PATH for shared libraries
    if 'LD_LIBRARY_PATH' in os.environ:
        os.environ['LD_LIBRARY_PATH'] = RAISIM_LIB_PATH + ':' + os.environ['LD_LIBRARY_PATH']
    else:
        os.environ['LD_LIBRARY_PATH'] = RAISIM_LIB_PATH


class GraspEvaluator:
    """Evaluate grasp success using RaiSim physics simulation with bimanual hands."""

    def __init__(
        self,
        right_hand_urdf: str,
        left_hand_urdf: str,
        object_urdf: str,
        simulation_dt: float = 0.0025,
        control_dt: float = 0.01,
        visualize: bool = False,
    ):
        """
        Initialize RaiSim environment for evaluation with both hands.

        Args:
            right_hand_urdf: Path to right hand MANO URDF
            left_hand_urdf: Path to left hand MANO URDF
            object_urdf: Path to object URDF
            simulation_dt: Physics timestep (default: 0.0025s = 400Hz)
            control_dt: Control timestep (default: 0.01s = 100Hz)
            visualize: Whether to enable visualization server
        """
        self.right_hand_urdf = right_hand_urdf
        self.left_hand_urdf = left_hand_urdf
        self.object_urdf = object_urdf
        self.simulation_dt = simulation_dt
        self.control_dt = control_dt
        self.integration_steps = int(control_dt / simulation_dt)
        self.visualize = visualize

        self.world = None
        self.right_hand = None
        self.left_hand = None
        self.object = None
        self.server = None

        # GC dimension for MANO URDF: [pos(3), euler(3), joints(45)] = 51
        self.gc_dim = 51

        self._raisim_available = False
        self._init_raisim()

    # Class-level flag to only print warning once
    _raisim_warning_shown = False

    def _init_raisim(self):
        """Initialize RaiSim world with both hands."""
        try:
            import raisimpy as raisim
            self._raisim = raisim
            self._raisim_available = True
        except ImportError:
            if not GraspEvaluator._raisim_warning_shown:
                print("Warning: raisimpy not available, using placeholder evaluation")
                GraspEvaluator._raisim_warning_shown = True
            self._raisim_available = False
            return

        # Create world
        self.world = raisim.World()
        self.world.setTimeStep(self.simulation_dt)

        # Note: We do NOT add ground plane because SceneHOI uses Y-up coordinates
        # while RaiSim uses Z-up. For kinematic evaluation, ground is not needed.
        # self.world.addGround()

        # Set material properties
        self.world.setMaterialPairProp("object", "finger", 3.0, 0.0, 0.0, 3.0, 0.1)
        self.world.setMaterialPairProp("finger", "finger", 3.0, 0.0, 0.0, 3.0, 0.1)

        # Save current directory
        original_cwd = os.getcwd()

        # Add right hand (need to be in URDF directory for relative mesh paths)
        if os.path.exists(self.right_hand_urdf):
            right_hand_urdf_abs = os.path.abspath(self.right_hand_urdf)
            right_hand_urdf_dir = os.path.dirname(right_hand_urdf_abs)
            os.chdir(right_hand_urdf_dir)
            self.right_hand = self.world.addArticulatedSystem(right_hand_urdf_abs)
            self.right_hand.setControlMode(raisim.ControlMode.PD_PLUS_FEEDFORWARD_TORQUE)
            os.chdir(original_cwd)

            # Set PD gains (from GraspXL)
            n_dof = self.right_hand.getDOF()
            pgain = np.zeros(n_dof)
            dgain = np.zeros(n_dof)
            pgain[:6] = 1.0      # Wrist position/orientation
            pgain[6:] = 50.0     # Finger joints
            dgain[:6] = 0.05
            dgain[6:] = 0.4
            self.right_hand.setPdGains(pgain, dgain)
        else:
            print(f"Warning: Right hand URDF not found: {self.right_hand_urdf}")

        # Add left hand
        if os.path.exists(self.left_hand_urdf):
            left_hand_urdf_abs = os.path.abspath(self.left_hand_urdf)
            left_hand_urdf_dir = os.path.dirname(left_hand_urdf_abs)
            os.chdir(left_hand_urdf_dir)
            self.left_hand = self.world.addArticulatedSystem(left_hand_urdf_abs)
            self.left_hand.setControlMode(raisim.ControlMode.PD_PLUS_FEEDFORWARD_TORQUE)
            os.chdir(original_cwd)

            # Set PD gains (same as right hand)
            n_dof = self.left_hand.getDOF()
            pgain = np.zeros(n_dof)
            dgain = np.zeros(n_dof)
            pgain[:6] = 1.0
            pgain[6:] = 50.0
            dgain[:6] = 0.05
            dgain[6:] = 0.4
            self.left_hand.setPdGains(pgain, dgain)
        else:
            print(f"Warning: Left hand URDF not found: {self.left_hand_urdf}")

        # Add object if URDF exists
        if os.path.exists(self.object_urdf):
            object_urdf_abs = os.path.abspath(self.object_urdf)
            object_urdf_dir = os.path.dirname(object_urdf_abs)
            os.chdir(object_urdf_dir)
            self.object = self.world.addArticulatedSystem(object_urdf_abs)
            os.chdir(original_cwd)
        else:
            print(f"Warning: Object URDF not found: {self.object_urdf}")

        # Start visualization server if enabled
        if self.visualize:
            self.server = self._raisim.RaisimServer(self.world)
            self.server.launchServer(8080)
            print("=" * 60)
            print("VISUALIZATION SERVER STARTED")
            print("=" * 60)
            print("1. Download RaiSimUnity from:")
            print("   https://github.com/raisimTech/raisimUnity/releases")
            print("2. Run RaiSimUnity and click 'Connect'")
            print("3. Default address: localhost:8080")
            print("=" * 60)
            input("Press Enter when RaiSimUnity is connected...")

    def _set_hand_state(self, hand, pos: np.ndarray, rot_mat: np.ndarray, joints: np.ndarray):
        """
        Set hand state using position, rotation matrix, and joint angles.

        This matches the approach used in visualize_trajectory.py for proper
        hand pose setting in RaiSim.

        Args:
            hand: RaiSim ArticulatedSystem for hand
            pos: (3,) wrist position
            rot_mat: (3, 3) wrist rotation matrix
            joints: (45,) finger joint angles
        """
        if hand is None:
            return
        # Set base position
        hand.setBasePos(pos.astype(np.float64))
        # Set base orientation using rotation matrix
        hand.setBaseOrientation(rot_mat.astype(np.float64))
        # Set generalized coordinates with zeros for base (pos/rot already set)
        gc = np.zeros(self.gc_dim, dtype=np.float64)
        gc[6:] = joints  # Only set joint angles
        hand.setGeneralizedCoordinate(gc)

    def evaluate_trajectory(
        self,
        right_hand_pos: np.ndarray,
        right_hand_rot_mat: np.ndarray,
        right_hand_joints: np.ndarray,
        left_hand_pos: np.ndarray,
        left_hand_rot_mat: np.ndarray,
        left_hand_joints: np.ndarray,
        obj_pos: np.ndarray,
        obj_quat: np.ndarray,
        mode: str = 'kinematic',
        grasp_frame: int = 50,
        lift_threshold: float = 0.05,
    ) -> Dict:
        """
        Evaluate a single trajectory with both hands.

        Args:
            right_hand_pos: (T, 3) right hand wrist positions
            right_hand_rot_mat: (T, 3, 3) right hand rotation matrices
            right_hand_joints: (T, 45) right hand joint angles
            left_hand_pos: (T, 3) left hand wrist positions
            left_hand_rot_mat: (T, 3, 3) left hand rotation matrices
            left_hand_joints: (T, 45) left hand joint angles
            obj_pos: (T, 3) object positions
            obj_quat: (T, 4) object quaternions (wxyz)
            mode: 'kinematic' (direct state setting) or 'pd_tracking' (PD control)
            grasp_frame: Frame index where grasp should be established
            lift_threshold: Height increase threshold for lift success (meters)

        Returns:
            Dict with evaluation metrics
        """
        if not self._raisim_available:
            return self._placeholder_evaluation(
                right_hand_pos, left_hand_pos, obj_pos, grasp_frame
            )

        T = right_hand_pos.shape[0]

        metrics = {
            'contact_established': False,
            'grasp_stable': False,
            'lift_success': False,
            'max_penetration': 0.0,
            'contact_count_at_grasp': 0,
            'right_hand_contact_count': 0,
            'left_hand_contact_count': 0,
            'total_contact_frames': 0,
            'final_object_height': 0.0,
            'initial_object_height': 0.0,
        }

        if self.object is None:
            return metrics

        # Set initial object pose
        obj_gc_init = np.concatenate([obj_pos[0], obj_quat[0]]).astype(np.float64)
        self.object.setGeneralizedCoordinate(obj_gc_init)
        self.object.setGeneralizedVelocity(np.zeros(6))

        contact_history = []
        object_height_history = []

        for t in range(T):
            if mode == 'kinematic':
                # Directly set hand states
                self._set_hand_state(
                    self.right_hand,
                    right_hand_pos[t],
                    right_hand_rot_mat[t],
                    right_hand_joints[t]
                )
                self._set_hand_state(
                    self.left_hand,
                    left_hand_pos[t],
                    left_hand_rot_mat[t],
                    left_hand_joints[t]
                )

                # Set velocities to zero
                if self.right_hand is not None:
                    self.right_hand.setGeneralizedVelocity(np.zeros(self.right_hand.getDOF()))
                if self.left_hand is not None:
                    self.left_hand.setGeneralizedVelocity(np.zeros(self.left_hand.getDOF()))

                # Also set object state kinematically
                obj_gc = np.concatenate([obj_pos[t], obj_quat[t]]).astype(np.float64)
                self.object.setGeneralizedCoordinate(obj_gc)
                self.object.setGeneralizedVelocity(np.zeros(6))
            else:
                # PD tracking mode - build GC targets
                # This is more complex and may need additional implementation
                pass

            # Step physics only if not in visualization mode
            # In visualization mode, we do pure kinematic playback (no physics)
            if not self.visualize:
                for _ in range(self.integration_steps):
                    self.world.integrate()

            # Measure contacts from both hands (skip if visualizing to avoid crashes)
            if not self.visualize:
                right_contacts = self._get_hand_object_contacts(self.right_hand)
                left_contacts = self._get_hand_object_contacts(self.left_hand)
                total_contacts = len(right_contacts) + len(left_contacts)
            else:
                total_contacts = 0
            contact_history.append(total_contacts)

            # Track object height (Y-up in SceneHOI, so use Y coordinate)
            obj_gc = self.object.getGeneralizedCoordinate()
            obj_height = obj_gc[1]  # Y coordinate for Y-up system
            object_height_history.append(obj_height)

            # Check contact at grasp frame
            if t == grasp_frame and total_contacts >= 3:
                metrics['contact_established'] = True
                metrics['contact_count_at_grasp'] = total_contacts
                metrics['right_hand_contact_count'] = len(right_contacts)
                metrics['left_hand_contact_count'] = len(left_contacts)

            # Visualization sync
            if self.visualize:
                import time
                time.sleep(self.control_dt)

        # Post-trajectory analysis
        metrics['total_contact_frames'] = sum(1 for c in contact_history if c > 0)
        metrics['initial_object_height'] = object_height_history[0] if object_height_history else 0
        metrics['final_object_height'] = object_height_history[-1] if object_height_history else 0

        # Check lift success (using Y for Y-up coordinate system)
        if len(object_height_history) > grasp_frame:
            initial_height = object_height_history[0]
            max_height = max(object_height_history[grasp_frame:])
            if max_height - initial_height > lift_threshold:
                metrics['lift_success'] = True

        # Check grasp stability (object doesn't drop significantly after grasp)
        if metrics['contact_established'] and len(object_height_history) > grasp_frame:
            post_grasp_heights = object_height_history[grasp_frame:]
            height_drop = max(post_grasp_heights) - min(post_grasp_heights)
            if height_drop < 0.02:  # Less than 2cm variation
                metrics['grasp_stable'] = True

        return metrics

    def _get_hand_object_contacts(self, hand) -> List:
        """Get contacts between a specific hand and object."""
        if hand is None:
            return []

        contacts = []
        for contact in hand.getContacts():
            if self.object is not None:
                if contact.getPairObjectIndex() == self.object.getIndexInWorld():
                    contacts.append(contact)
        return contacts

    def _placeholder_evaluation(
        self,
        right_hand_pos: np.ndarray,
        left_hand_pos: np.ndarray,
        obj_pos: np.ndarray,
        grasp_frame: int,
    ) -> Dict:
        """
        Placeholder evaluation when RaiSim is not available.
        Uses simple heuristics based on trajectory.
        """
        T = right_hand_pos.shape[0]

        # Simple heuristics - check distance from both hands to object
        right_to_obj_dist = np.linalg.norm(right_hand_pos - obj_pos, axis=1)
        left_to_obj_dist = np.linalg.norm(left_hand_pos - obj_pos, axis=1)

        # Use minimum distance from either hand
        min_dist = min(np.min(right_to_obj_dist), np.min(left_to_obj_dist))
        contact_established = min_dist < 0.1  # Within 10cm

        # Check object height change (using Y for Y-up coordinate system)
        initial_height = obj_pos[0, 1]  # Y coordinate
        final_height = obj_pos[-1, 1]
        lift_success = (final_height - initial_height) > 0.05

        return {
            'contact_established': contact_established,
            'grasp_stable': contact_established and lift_success,
            'lift_success': lift_success,
            'max_penetration': 0.0,
            'contact_count_at_grasp': 3 if contact_established else 0,
            'right_hand_contact_count': 0,
            'left_hand_contact_count': 0,
            'total_contact_frames': int(T * 0.5) if contact_established else 0,
            'initial_object_height': initial_height,
            'final_object_height': final_height,
            'min_right_hand_obj_distance': np.min(right_to_obj_dist),
            'min_left_hand_obj_distance': np.min(left_to_obj_dist),
        }

    def close(self):
        """Clean up resources."""
        if self.server is not None:
            self.server.killServer()


def evaluate_samples(
    sample_path: str,
    object_urdfs_dir: str,
    right_hand_urdf: str,
    left_hand_urdf: str,
    output_path: str = None,
    max_samples: int = None,
    visualize: bool = False,
) -> Dict:
    """
    Evaluate all samples in a results file with bimanual hands.

    Args:
        sample_path: Path to results_*.npy file
        object_urdfs_dir: Directory containing object URDFs
        right_hand_urdf: Path to right hand URDF
        left_hand_urdf: Path to left hand URDF
        output_path: Optional path to save results
        max_samples: Maximum number of samples to evaluate
        visualize: Enable visualization

    Returns:
        Dict with aggregated metrics
    """
    from simulation.raisim_converter import SceneHOIToRaiSimConverter

    # Load samples
    data = np.load(sample_path, allow_pickle=True).item()
    motions = data['motion']  # (N, 1, T, 117)
    data_ids = data.get('data_id', [str(i) for i in range(len(motions))])

    if max_samples is not None:
        motions = motions[:max_samples]
        data_ids = data_ids[:max_samples]

    print(f"Loaded {len(motions)} samples from {sample_path}")

    # Initialize converter
    converter = SceneHOIToRaiSimConverter()

    # Evaluate each sample
    all_results = []
    success_count = 0
    contact_count = 0

    for i in range(len(motions)):
        motion = motions[i, 0]  # (T, 117)
        data_id = data_ids[i] if i < len(data_ids) else str(i)

        # Extract object name
        obj_name = converter.extract_object_name(data_id)
        object_urdf = os.path.join(object_urdfs_dir, obj_name, f"{obj_name}.urdf")

        # Convert to RaiSim format
        converted = converter.convert_motion(motion)

        # Extract hand data matching visualize_trajectory.py format
        right_pos = converted['right_hand_euler'][:, :3]      # (T, 3)
        right_rot_mat = converted['right_hand_rot_mat']       # (T, 3, 3)
        right_joints = converted['right_hand_euler'][:, 6:]   # (T, 45)

        left_pos = converted['left_hand_euler'][:, :3]        # (T, 3)
        left_rot_mat = converted['left_hand_rot_mat']         # (T, 3, 3)
        left_joints = converted['left_hand_euler'][:, 6:]     # (T, 45)

        # Evaluate
        evaluator = GraspEvaluator(
            right_hand_urdf=right_hand_urdf,
            left_hand_urdf=left_hand_urdf,
            object_urdf=object_urdf,
            visualize=visualize and i == 0,  # Only visualize first sample
        )

        metrics = evaluator.evaluate_trajectory(
            right_hand_pos=right_pos,
            right_hand_rot_mat=right_rot_mat,
            right_hand_joints=right_joints,
            left_hand_pos=left_pos,
            left_hand_rot_mat=left_rot_mat,
            left_hand_joints=left_joints,
            obj_pos=converted['obj_pos'],
            obj_quat=converted['obj_quat'],
        )

        metrics['sample_id'] = i
        metrics['data_id'] = data_id
        metrics['object_name'] = obj_name

        all_results.append(metrics)

        if metrics.get('lift_success', False):
            success_count += 1
        if metrics.get('contact_established', False):
            contact_count += 1

        evaluator.close()

        if (i + 1) % 50 == 0:
            print(f"Evaluated {i+1}/{len(motions)} samples "
                  f"(success: {success_count}, contact: {contact_count})")

    # Aggregate results
    aggregated = {
        'total_samples': len(motions),
        'success_count': success_count,
        'contact_count': contact_count,
        'success_rate': success_count / len(motions) if len(motions) > 0 else 0,
        'contact_rate': contact_count / len(motions) if len(motions) > 0 else 0,
        'detailed_results': all_results,
    }

    # Save results
    if output_path:
        np.save(output_path, aggregated, allow_pickle=True)
        print(f"Results saved to {output_path}")

    return aggregated


if __name__ == "__main__":
    # Test evaluator with bimanual hands
    print("Testing GraspEvaluator with bimanual hands...")

    right_hand_urdf = "related_work/artigrasp/rsc/mano_double/rhand_mano.urdf"
    left_hand_urdf = "related_work/artigrasp/rsc/mano_double/lhand_mano.urdf"
    object_urdf = "assets/object_urdfs/mug/mug.urdf"

    evaluator = GraspEvaluator(right_hand_urdf, left_hand_urdf, object_urdf)

    # Create dummy trajectory
    T = 100
    right_pos = np.random.randn(T, 3).astype(np.float32) * 0.1
    right_rot_mat = np.tile(np.eye(3), (T, 1, 1)).astype(np.float32)
    right_joints = np.zeros((T, 45), dtype=np.float32)

    left_pos = np.random.randn(T, 3).astype(np.float32) * 0.1 + np.array([0.2, 0, 0])
    left_rot_mat = np.tile(np.eye(3), (T, 1, 1)).astype(np.float32)
    left_joints = np.zeros((T, 45), dtype=np.float32)

    obj_pos = np.zeros((T, 3), dtype=np.float32)
    obj_pos[:, 1] = 0.5  # Object at Y height 0.5 (Y-up)
    obj_quat = np.tile([1, 0, 0, 0], (T, 1)).astype(np.float32)

    metrics = evaluator.evaluate_trajectory(
        right_hand_pos=right_pos,
        right_hand_rot_mat=right_rot_mat,
        right_hand_joints=right_joints,
        left_hand_pos=left_pos,
        left_hand_rot_mat=left_rot_mat,
        left_hand_joints=left_joints,
        obj_pos=obj_pos,
        obj_quat=obj_quat,
    )
    print("Evaluation result:", metrics)

    evaluator.close()
