"""Dedicated processing pipeline for Environment 1 (Multi-Source Perception Fusion)."""
from .degradation import DegradationInjector
from .perception import Tracker, perceive_by_mode, annotate, render_projection_view, render_fusion_comparison
from .evaluator import FusionEvaluator


class FusionPipeline:
    """Owns degradation injection, multi-modal perception, tracking, and fusion evaluation."""

    def __init__(self, initial_config=None, scenario_profile=None):
        self.injector = DegradationInjector(initial_config, scenario_profile)
        self.tracker = Tracker()
        self.evaluator = FusionEvaluator()

    def configure(self, payload):
        return self.injector.update(payload)

    def reset_state(self):
        self.tracker = Tracker()
        self.evaluator = FusionEvaluator()

    def process(self, frame, overview, truth):
        active_frame, cfg_dict = self.injector.apply(frame)
        mode = cfg_dict['perception_mode']
        degs = cfg_dict['degradations']
        # Evaluate every modality on the same degraded sensor frame; truth never enters perception.
        modes = {m: perceive_by_mode(active_frame, mode=m, degradations=degs)
                 for m in ('fusion', 'rgb_only', 'depth_only', 'lidar_only')}
        detections = modes[mode]
        tracks = self.tracker.update(detections, active_frame.time)
        eval_summary = self.evaluator.evaluate(active_frame, detections, tracks, truth, cfg_dict, modes)
        baseline_mode = mode if mode != 'fusion' else 'rgb_only'
        images = {
            'overview': overview,
            'rgb': active_frame.rgb,
            'projection': render_projection_view(active_frame),
            'fusion': annotate(active_frame, detections, mode=mode, degradations=degs),
            'fusion_compare': render_fusion_comparison(
                active_frame, modes[baseline_mode], modes['fusion'], pre_mode=baseline_mode, eval_summary=eval_summary
            ),
        }
        return active_frame, detections, tracks, eval_summary, images

    def export_evaluation(self, scene, cfg):
        return self.evaluator.export_report(scene, cfg)
