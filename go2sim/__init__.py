"""Go2 Dual-Environment Embodied Intelligence Validation Platform.

Three-layer architecture:
- go2sim.core         Shared physics, scene layouts, virtual sensors, and Gazebo/MuJoCo engines
- go2sim.fusion_env   Environment 1: Multi-Source Heterogeneous Perception Fusion
- go2sim.modeling_env Environment 2: Environment Perception & Modeling
"""
from . import core, fusion_env, modeling_env

__all__ = ['core', 'fusion_env', 'modeling_env']
