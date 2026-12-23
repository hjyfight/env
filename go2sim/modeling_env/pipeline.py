"""Dedicated processing pipeline for Environment 2 (Environment Perception & Modeling)."""
from ..core.observations import detect_rgb, fuse, Tracker
from .mapping import DualOccupancyMapper
from .modeling import SceneHistory
from .evaluator import ModelingEvaluator


class ModelingPipeline:
    """Owns dynamic-filtered occupancy mapping, ghost comparison, temporal history, and structure evaluation."""

    def __init__(self, layout, mapping_cfg):
        self.tracker = Tracker()
        self.dual_mapper = DualOccupancyMapper(mapping_cfg)
        self.mapping = self.dual_mapper.static_map
        self.history = SceneHistory(
            self.mapping.grid.shape,
            bounds=self.mapping.bounds,
            resolution=self.mapping.resolution,
        )
        self.evaluator = ModelingEvaluator(layout, mapping_cfg)

    def process(self, frame, overview, robot_xy, dt, movable_runtime=None):
        detections = fuse(frame, detect_rgb(frame.rgb))
        tracks = self.tracker.update(detections, frame.time)
        self.dual_mapper.update(frame.points, frame.lidar_origin, tracks, dt)
        # First compute preliminary movable bay status for history relocation logging, then full evaluation.
        eval_summary, ghost_mask = self.evaluator.evaluate(self.dual_mapper, tracks, movable_runtime, None)
        changes = self.history.update(self.mapping.occupancy(), tracks, frame.time, eval_summary['movable_obstacles'])
        eval_summary['layer_overlays']['added_cells_xy'] = changes.get('highlight_added_xy', [])
        eval_summary['layer_overlays']['cleared_cells_xy'] = changes.get('highlight_cleared_xy', [])
        images = {
            'overview': overview,
            'map': self.mapping.image(),
            'ghost_compare': self.dual_mapper.render_ghost_comparison(
                ghost_mask, tracks, robot_xy, eval_summary['ghost_suppression_rate_pct']
            ),
        }
        return detections, tracks, changes, eval_summary, images

    def export_evaluation(self, scene):
        return self.evaluator.export_report(scene, self.history)
