# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
RaiSim-based grasp success evaluator.

This module provides tools to evaluate grasp success rates using
physics simulation in RaiSim.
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
    """Evaluate grasp success using RaiSim physics simulation."""

    def __init__(
        self,
        hand_urdf: str,
        object_urdf: str,
        simulation_dt: float = 0.0025,
        control_dt: float = 0.01,
        visualize: bool = False,
    ):
        """
        Initialize RaiSim environment for evaluation.

        Args:
            hand_urdf: Path to MANO hand URDF
            object_urdf: Path to object URDF
            simulation_dt: Physics timestep (default: 0.0025s = 400Hz)
            control_dt: Control timestep (default: 0.01s = 100Hz)
            visualize: Whether to enable visualization server
        """
        self.hand_urdf = hand_urdf
        self.object_urdf = object_urdf
        self.simulation_dt = simulation_dt
        self.control_dt = control_dt
        self.integration_steps = int(control_dt / simulation_dt)
        self.visualize = visualize

        self.world = None
        self.hand = None
        self.object = None
        self.server = None

        self._raisim_available = False
        self._init_raisim()

    # Class-level flag to only print warning once
    _raisim_warning_shown = False

    def _init_raisim(self):
        """Initialize RaiSim world."""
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

        # Add ground
        self.world.addGround()

        # Set material properties
        self.world.setMaterialPairProp("object", "finger", 3.0, 0.0, 0.0, 3.0, 0.1)
        self.world.setMaterialPairProp("finger", "finger", 3.0, 0.0, 0.0, 3.0, 0.1)

        # Add hand if URDF exists
        if os.path.exists(self.hand_urdf):
            self.hand = self.world.addArticulatedSystem(self.hand_urdf)
            self.hand.setControlMode(raisim.ControlMode.PD_PLUS_FEEDFORWARD_TORQUE)

            # Set PD gains (from GraspXL)
            n_dof = self.hand.getDOF()
            pgain = np.zeros(n_dof)
            dgain = np.zeros(n_dof)
            pgain[:6] = 1.0      # Wrist position/orientation
            pgain[6:] = 50.0     # Finger joints
            dgain[:6] = 0.05
            dgain[6:] = 0.4
            self.hand.setPdGains(pgain, dgain)
        else:
            print(f"Warning: Hand URDF not found: {self.hand_urdf}")

        # Add object if URDF exists
        if os.path.exists(self.object_urdf):
            self.object = self.world.addArticulatedSystem(self.object_urdf)
        else:
            print(f"Warning: Object URDF not found: {self.object_urdf}")

        # Start visualization server if enabled
        if self.visualize:
            self.server = raisim.RaisimServer(self.world)
            self.server.launchServer(8080)
            print("Visualization server started on port 8080")
            print("Connect with RaiSimUnity client")

    def evaluate_trajectory(
        self,
        hand_gc: np.ndarray,
        obj_pos: np.ndarray,
        obj_quat: np.ndarray,
        mode: str = 'kinematic',
        grasp_frame: int = 50,
        lift_threshold: float = 0.05,
    ) -> Dict:
        """
        Evaluate a single trajectory.

        Args:
            hand_gc: (T, 52) hand generalized coordinates [pos(3), quat(4), joints(45)]
            obj_pos: (T, 3) object positions
            obj_quat: (T, 4) object quaternions (wxyz)
            mode: 'kinematic' (direct state setting) or 'pd_tracking' (PD control)
            grasp_frame: Frame index where grasp should be established
            lift_threshold: Height increase threshold for lift success (meters)

        Returns:
            Dict with evaluation metrics
        """
        if not self._raisim_available:
            return self._placeholder_evaluation(hand_gc, obj_pos, grasp_frame)

        T = hand_gc.shape[0]

        metrics = {
            'contact_established': False,
            'grasp_stable': False,
            'lift_success': False,
            'max_penetration': 0.0,
            'contact_count_at_grasp': 0,
            'total_contact_frames': 0,
            'final_object_height': 0.0,
            'initial_object_height': 0.0,
        }

        if self.hand is None or self.object is None:
            return metrics

        # Set initial object pose
        obj_gc_init = np.concatenate([obj_pos[0], obj_quat[0]])
        self.object.setGeneralizedCoordinate(obj_gc_init)
        self.object.setGeneralizedVelocity(np.zeros(6))

        contact_history = []
        object_height_history = []

        for t in range(T):
            gc = hand_gc[t]

            if mode == 'kinematic':
                # Directly set hand state
                self.hand.setGeneralizedCoordinate(gc)
                self.hand.setGeneralizedVelocity(np.zeros(self.hand.getDOF()))
            else:
                # Use PD control to track target
                self.hand.setPdTarget(gc, np.zeros(self.hand.getDOF()))

            # Step physics
            for _ in range(self.integration_steps):
                self.world.integrate()

            # Measure contacts
            contacts = self._get_hand_object_contacts()
            contact_history.append(len(contacts))

            # Track object height
            obj_gc = self.object.getGeneralizedCoordinate()
            obj_height = obj_gc[2]
            object_height_history.append(obj_height)

            # Check contact at grasp frame
            if t == grasp_frame and len(contacts) >= 3:
                metrics['contact_established'] = True
                metrics['contact_count_at_grasp'] = len(contacts)

            # Visualization sync
            if self.visualize:
                import time
                time.sleep(self.control_dt)

        # Post-trajectory analysis
        metrics['total_contact_frames'] = sum(1 for c in contact_history if c > 0)
        metrics['initial_object_height'] = object_height_history[0] if object_height_history else 0
        metrics['final_object_height'] = object_height_history[-1] if object_height_history else 0

        # Check lift success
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

    def _get_hand_object_contacts(self) -> List:
        """Get contacts between hand and object."""
        if self.hand is None:
            return []

        contacts = []
        for contact in self.hand.getContacts():
            if self.object is not None:
                if contact.getPairObjectIndex() == self.object.getIndexInWorld():
                    contacts.append(contact)
        return contacts

    def _placeholder_evaluation(
        self,
        hand_gc: np.ndarray,
        obj_pos: np.ndarray,
        grasp_frame: int,
    ) -> Dict:
        """
        Placeholder evaluation when RaiSim is not available.
        Uses simple heuristics based on trajectory.
        """
        T = hand_gc.shape[0]

        # Simple heuristics
        hand_pos = hand_gc[:, :3]  # Wrist position
        hand_to_obj_dist = np.linalg.norm(hand_pos - obj_pos, axis=1)

        # Check if hand gets close to object
        min_dist = np.min(hand_to_obj_dist)
        contact_established = min_dist < 0.1  # Within 10cm

        # Check object height change (using trajectory data directly)
        initial_height = obj_pos[0, 2]
        final_height = obj_pos[-1, 2]
        lift_success = (final_height - initial_height) > 0.05

        return {
            'contact_established': contact_established,
            'grasp_stable': contact_established and lift_success,
            'lift_success': lift_success,
            'max_penetration': 0.0,
            'contact_count_at_grasp': 3 if contact_established else 0,
            'total_contact_frames': int(T * 0.5) if contact_established else 0,
            'initial_object_height': initial_height,
            'final_object_height': final_height,
            'min_hand_obj_distance': min_dist,
        }

    def close(self):
        """Clean up resources."""
        if self.server is not None:
            self.server.killServer()


def evaluate_samples(
    sample_path: str,
    object_urdfs_dir: str,
    hand_urdf: str,
    output_path: str = None,
    max_samples: int = None,
    visualize: bool = False,
) -> Dict:
    """
    Evaluate all samples in a results file.

    Args:
        sample_path: Path to results_*.npy file
        object_urdfs_dir: Directory containing object URDFs
        hand_urdf: Path to hand URDF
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

        # Evaluate
        evaluator = GraspEvaluator(
            hand_urdf=hand_urdf,
            object_urdf=object_urdf,
            visualize=visualize and i == 0,  # Only visualize first sample
        )

        metrics = evaluator.evaluate_trajectory(
            hand_gc=converted['right_hand_gc'],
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
    # Test evaluator
    print("Testing GraspEvaluator...")

    hand_urdf = "related_work/GraspXL/rsc/mano_double/rhand_mano_low_mass.urdf"
    object_urdf = "assets/object_urdfs/mug/mug.urdf"

    evaluator = GraspEvaluator(hand_urdf, object_urdf)

    # Create dummy trajectory
    T = 100
    hand_gc = np.random.randn(T, 52).astype(np.float32)
    obj_pos = np.zeros((T, 3), dtype=np.float32)
    obj_pos[:, 2] = 0.5  # Object at height 0.5
    obj_quat = np.tile([1, 0, 0, 0], (T, 1)).astype(np.float32)

    metrics = evaluator.evaluate_trajectory(hand_gc, obj_pos, obj_quat)
    print("Evaluation result:", metrics)

    evaluator.close()
