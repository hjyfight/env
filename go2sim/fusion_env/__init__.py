"""Environment 1: Multi-Source Heterogeneous Perception Fusion Verification Environment."""
from .degradation import DegradationInjector, PERCEPTION_MODES, DEGRADATION_KEYS
from .perception import (Detection, detect_rgb, detect_lidar_clusters, detect_depth_clusters,
                         fuse, merge_fragments, Track, Tracker, annotate, render_projection_view,
                         render_fusion_comparison)
from .evaluator import FusionEvaluator
from .pipeline import FusionPipeline

__all__ = [
    'DegradationInjector', 'PERCEPTION_MODES', 'DEGRADATION_KEYS',
    'Detection', 'detect_rgb', 'detect_lidar_clusters', 'detect_depth_clusters',
    'fuse', 'merge_fragments', 'Track', 'Tracker', 'annotate', 'render_projection_view',
    'render_fusion_comparison',
    'FusionEvaluator', 'FusionPipeline',
]
