# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Simple evaluator for EgoDex dataset.
Since EgoDex has different object/sequence formats than GRAB,
this evaluator provides basic metrics without physics simulation.
"""

import numpy as np
from scipy.spatial.distance import pdist


class EvalNodeEgoDex:
    """Simple evaluator for EgoDex grasp sequences."""

    def __init__(self, mano_model_path=None):
        self.mano_model_path = mano_model_path

    def evaluate_seqs(self, samples, seq_names, seq_lens, samples_kf=None,
                      eval_physics=False, eval_grasp_reference=False,
                      num_reps=1, num_downsample_frames=15, fps_data=20):
        """
        Evaluate sequences with basic metrics.
        Physics metrics are not computed for EgoDex since object meshes
        are not available in the same format as GRAB.
        """
        # Return empty metrics - EgoDex doesn't have physics evaluation
        return {
            'inter_volume': [],
            'inter_depth': [],
            'inter_depth_max': [],
            'contact_ratio': [],
            'ivu': [],
            'jerk_pos': [],
            'jerk_ang': [],
            'num_contact_frames': [],
            't_vel': [],
            'handedness': [],
            'grasp_error': [],
            'acc_glob_pos': [],
            'acc_loc_pos': [],
            'acc_glob_rot': [],
            'acc_loc_rot': [],
        }

    def evaluate_overall_diversity(self, all_motions_downsampled):
        """Compute diversity metric across all generated motions."""
        if len(all_motions_downsampled) < 2:
            return 0.0

        # Flatten motions for diversity computation
        flat_motions = all_motions_downsampled.reshape(len(all_motions_downsampled), -1)

        # Compute pairwise distances
        distances = pdist(flat_motions, metric='euclidean')

        return float(np.mean(distances))
