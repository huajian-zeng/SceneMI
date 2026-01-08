# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
RaiSim-based physics simulation and evaluation for SceneHOI trajectories.

This package provides tools to:
1. Convert SceneHOI motion representations to RaiSim format
2. Generate object URDFs from GRAB meshes
3. Evaluate grasp success rates using physics simulation
4. Visualize trajectories in real-time using RaiSimUnity
"""

# Lazy imports to avoid dependency issues when running standalone scripts
def __getattr__(name):
    if name == 'SceneHOIToRaiSimConverter':
        from simulation.raisim_converter import SceneHOIToRaiSimConverter
        return SceneHOIToRaiSimConverter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'SceneHOIToRaiSimConverter',
]
