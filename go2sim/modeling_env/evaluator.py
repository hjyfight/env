"""Quantitative environment modeling evaluator: static consistency, ghost suppression, layered inventory."""
import math
import cv2
import numpy as np


def _human_label(name, role):
    low = name.lower()
    if 'guard_booth' in low or 'watch' in low:
        return '周界值班岗亭'
    if 'service_building' in low or 'gatehouse' in low:
        return '周界附属建筑'
    if 'planter' in low or 'island' in low:
        return '中央景观岛/路障'
    if 'kiosk' in low or 'transformer' in low:
        return '外场配电箱/亭'
    if 'tree' in low:
        return '室外行道树'
    if 'bollard' in low:
        return '固定防撞路桩'
    if 'column' in low or 'pillar' in low:
        return '走廊结构立柱'
    if 'bench' in low:
        return '走廊休息长椅'
    if 'reception' in low or 'counter' in low:
        return '走廊接待台/消防柜'
    if 'hydrant' in low:
        return '消防设备柜'
    if 'desk' in low or 'table' in low or 'workbench' in low:
        return '固定桌体/工作台'
    if 'cabinet' in low or 'rack' in low or 'shelf' in low:
        return '固定柜体/机架'
    if 'crate' in low or 'pallet' in low:
        return '固定堆放台'
    if 'partition' in low or 'roomfront' in low or 'door' in low:
        return '室内隔墙与门洞'
    if 'wall' in low:
        return '建筑外围墙体'
    return '固定障碍物' if role == 'fixed_obstacle' else '静态空间结构'


class ModelingEvaluator:
    """Evaluates static structure fidelity, dynamic ghost suppression, and movable obstacle flips."""

    def __init__(self, layout, mapping_cfg):
        self.layout = layout
        self.bounds = list(mapping_cfg['bounds'])
        self.resolution = float(mapping_cfg['resolution'])
        xmin, xmax, ymin, ymax = self.bounds
        self.rows = int(np.ceil((ymax - ymin) / self.resolution))
        self.cols = int(np.ceil((xmax - xmin) / self.resolution))
        self.ref_structure = np.zeros((self.rows, self.cols), dtype=bool)
        self.ref_fixed = np.zeros((self.rows, self.cols), dtype=bool)
        self.reference_items = []
        self._rasterize_reference()
        self.ref_static = self.ref_structure | self.ref_fixed
        self.ref_static_dilated = cv2.dilate(self.ref_static.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
        self.consistency_history = []
        self.recall_history = []
        self.suppression_history = []
        self.relocation_detected_total = 0
        self.prev_movable_idx = {}
        self.prev_movable_bay = {}
        self.prev_movable_xy = {}
        self.pending_relocations = {}
        self.previous_occupancy = None
        self.last_summary = {}

    def _box_mask(self, cx, cy, sx, sy, yaw_deg=0.0):
        mask = np.zeros((self.rows, self.cols), dtype=bool)
        # Compute axis-aligned coverage (or rotated polygon if yaw != 0).
        if abs(yaw_deg) < 1e-3:
            c0 = max(0, int(np.floor((cx - sx - self.bounds[0]) / self.resolution)))
            c1 = min(self.cols - 1, int(np.floor((cx + sx - self.bounds[0]) / self.resolution)))
            r0 = max(0, int(np.floor((cy - sy - self.bounds[2]) / self.resolution)))
            r1 = min(self.rows - 1, int(np.floor((cy + sy - self.bounds[2]) / self.resolution)))
            if c0 <= c1 and r0 <= r1:
                mask[r0:r1 + 1, c0:c1 + 1] = True
            return mask
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        corners = []
        for dx, dy in [(-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy)]:
            wx = cx + dx * c - dy * s
            wy = cy + dx * s + dy * c
            corners.append([
                int(np.floor((wx - self.bounds[0]) / self.resolution)),
                int(np.floor((wy - self.bounds[2]) / self.resolution)),
            ])
        canvas = np.zeros((self.rows, self.cols), dtype=np.uint8)
        cv2.fillConvexPoly(canvas, np.array(corners, np.int32), 1)
        return canvas.astype(bool)

    def _rasterize_reference(self):
        for obj in self.layout.get('geometries', []):
            if obj.get('kind') == 'plane' or obj.get('name') == 'floor' or obj.get('visual_only'):
                continue
            pos = obj['position_m']
            size = obj['size_m']
            # Skip objects completely outside LiDAR height slice [0.12, 1.9].
            z_low = pos[2] - (size[2] if len(size) > 2 else size[0])
            z_high = pos[2] + (size[2] if len(size) > 2 else size[0])
            if z_high < 0.12 or z_low > 1.95:
                continue
            sx = size[0]
            sy = size[1] if len(size) > 1 else size[0]
            yaw = float(obj.get('rpy_deg', [0, 0, 0])[2])
            volume = self._box_mask(pos[0], pos[1], sx, sy, yaw)
            # LiDAR observes exposed surfaces, not the interior of a solid cabinet or wall.
            mask = volume & ~cv2.erode(volume.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            role = obj.get('role', 'structure')
            if role == 'fixed_obstacle':
                self.ref_fixed |= mask
            else:
                self.ref_structure |= mask
            self.reference_items.append(dict(
                name=obj['name'],
                label=_human_label(obj['name'], role),
                role=role,
                center_xy=[round(float(pos[0]), 2), round(float(pos[1]), 2)],
                size_xy=[round(float(sx * 2), 2), round(float(sy * 2), 2)],
                half_size_xy=[round(float(sx), 2), round(float(sy), 2)],
                mask=mask,
                dilated_mask=cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool),
                cell_count=int(mask.sum()),
            ))

    def evaluate(self, dual_mapper, tracks, movable_runtime, changes):
        static_map = dual_mapper.static_map
        raw_map = dual_mapper.unfiltered_map
        occ_static = static_map.occupancy()
        occ_raw = raw_map.occupancy()
        observed = static_map.observed
        obs_cells = int(observed.sum())
        obs_area = round(obs_cells * (self.resolution ** 2), 1)

        # Build mask of currently active movable obstacles so they don't count as static false positives or ghosts.
        active_movable_mask = np.zeros((self.rows, self.cols), dtype=bool)
        movable_status = []
        for mob in (movable_runtime or []):
            name = mob['name']
            sx, sy = mob['size_m'][0], mob['size_m'][1]
            cx, cy = mob['position_m'][0], mob['position_m'][1]
            cur_mask = self._box_mask(cx, cy, sx + 0.15, sy + 0.15, mob.get('yaw_deg', 0.0))
            active_movable_mask |= cur_mask

            prev_idx = self.prev_movable_idx.get(name)
            if prev_idx is not None and prev_idx != mob['active_state_index'] and np.linalg.norm(
                    np.asarray(self.prev_movable_xy[name]) - [cx, cy]) > .05:
                self.prev_movable_bay[name] = self.prev_movable_xy[name]
                old_mask = self._box_mask(*self.prev_movable_xy[name], sx + .15, sy + .15)
                prior = self.previous_occupancy
                self.pending_relocations[name] = dict(
                    old_occupied=old_mask & (prior > 60),
                    new_unoccupied=cur_mask & (prior <= 60), detected=False,
                )
            elif prev_idx is not None and prev_idx != mob['active_state_index']:
                self.pending_relocations.pop(name, None)
            self.prev_movable_idx[name] = mob['active_state_index']
            self.prev_movable_xy[name] = [cx, cy]

            new_occ = int(((occ_static > 60) & cur_mask).sum())
            prev_xy = self.prev_movable_bay.get(name)
            old_cleared = 0
            if prev_xy is not None:
                prev_mask = self._box_mask(prev_xy[0], prev_xy[1], sx + 0.15, sy + 0.15, 0.0)
                old_cleared = int(((occ_static >= 0) & (occ_static < 40) & prev_mask).sum())
            pending = self.pending_relocations.get(name)
            if pending and not pending['detected']:
                cleared_evidence = pending['old_occupied'] & (occ_static >= 0) & (occ_static < 40)
                added_evidence = pending['new_unoccupied'] & (occ_static > 60)
                if cleared_evidence.any() or added_evidence.any():
                    pending['detected'] = True
                    self.relocation_detected_total += 1
            flipped = bool(pending and pending['detected'])
            status_zh = '已检测变位' if flipped else ('已建图占据' if new_occ > 0 else '待扫描观测')
            movable_status.append(dict(
                name=name,
                label=mob.get('label', name),
                active_state_index=mob['active_state_index'],
                states_count=mob['states_count'],
                active_zone=mob.get('active_zone', ''),
                active_xy=[round(float(cx), 2), round(float(cy), 2)],
                previous_xy=[round(float(v), 2) for v in prev_xy] if prev_xy is not None else None,
                size_xy=[round(float(sx * 2), 2), round(float(sy * 2), 2)],
                new_bay_occupied_cells=new_occ,
                old_bay_cleared_cells=old_cleared,
                detected_state_flip=flipped,
                status=status_zh,
            ))

        # Global surface recall exposes incomplete room coverage; also report observed-region recall.
        occ_cells_static = (occ_static > 60) & ~active_movable_mask
        occ_cells_static_dilated = cv2.dilate(occ_cells_static.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)

        obs_ref = self.ref_static & cv2.dilate(observed.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
        ref_total_obs = int(obs_ref.sum())
        tp_recall = int((obs_ref & occ_cells_static_dilated).sum())
        observed_recall = (tp_recall / ref_total_obs * 100.0) if ref_total_obs > 0 else 0.0
        recall = float((self.ref_static & occ_cells_static_dilated).sum()) / max(1, int(self.ref_static.sum())) * 100.0

        pred_total = int(occ_cells_static.sum())
        tp_prec = int((occ_cells_static & self.ref_static_dilated).sum())
        precision = (tp_prec / pred_total * 100.0) if pred_total > 0 else 0.0
        consistency = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Dynamic ghost suppression: spurious occupied cells in open dynamic space (outside static ref + active movable).
        open_space = ~self.ref_static_dilated & ~active_movable_mask
        ghost_unfiltered_mask = (occ_raw > 60) & open_space
        ghost_filtered_mask = (occ_static > 60) & open_space
        ghost_unfiltered = int(ghost_unfiltered_mask.sum())
        ghost_filtered = int(ghost_filtered_mask.sum())
        if ghost_unfiltered > 0:
            suppression_pct = round(max(0.0, (ghost_unfiltered - ghost_filtered) / ghost_unfiltered * 100.0), 1)
        else:
            suppression_pct = None  # No baseline ghost evidence: do not claim 100% suppression.

        if obs_cells > 30:
            self.consistency_history.append(consistency)
            self.recall_history.append(recall)
            if ghost_unfiltered > 0:
                self.suppression_history.append(suppression_pct)

        # Static structure & fixed obstacle inventory.
        inventory = []
        structure_overlays = []
        fixed_overlays = []
        for item in self.reference_items:
            if item['cell_count'] <= 0:
                continue
            hit = int((item['dilated_mask'] & (occ_static > 60)).sum())
            obs_near = int((item['dilated_mask'] & observed).sum())
            ratio = min(100.0, hit / max(1, item['cell_count']) * 100.0)
            if ratio >= 35.0:
                st = '已建图'
            elif hit > 0 or obs_near > 0:
                st = '部分观测'
            else:
                st = '未观测'
            entry = dict(
                name=item['name'],
                label=item['label'],
                role=item['role'],
                center_xy=item['center_xy'],
                size_xy=item['size_xy'],
                observed_pct=round(ratio, 1),
                status=st,
            )
            inventory.append(entry)
            ov = dict(name=item['name'], label=item['label'], cx=item['center_xy'][0], cy=item['center_xy'][1], w=item['size_xy'][0], h=item['size_xy'][1], status=st)
            if item['role'] == 'fixed_obstacle':
                fixed_overlays.append(ov)
            else:
                structure_overlays.append(ov)

        # Dynamic target modeling ledger.
        dynamic_ledger = []
        person_tracked = 0
        cart_tracked = 0
        for tr in tracks:
            vx, vy = tr.get('velocity', [0.0, 0.0])
            speed = math.hypot(vx, vy)
            if tr['kind'] == 'person':
                person_tracked += 1
            else:
                cart_tracked += 1
            if not tr.get('observed', True):
                motion = '短时遮挡预测'
            elif speed >= 0.15:
                motion = '持续移动中'
            else:
                motion = '低速/巡行'
            dynamic_ledger.append(dict(
                id=tr['id'],
                kind=tr['kind'],
                kind_zh='行人' if tr['kind'] == 'person' else '可移动障碍(推车)',
                position=[round(float(v), 2) for v in tr['position']],
                velocity=[round(float(vx), 2), round(float(vy), 2)],
                speed_mps=round(speed, 2),
                trail_points=len(tr.get('history', [])),
                motion_state=motion,
            ))

        summary = dict(
            observed_cells=obs_cells,
            observed_area_m2=obs_area,
            static_structure_consistency_pct=round(consistency, 1),
            static_mapping_recall_pct=round(recall, 1),
            observed_region_recall_pct=round(observed_recall, 1),
            reference_surface_cells=int(self.ref_static.sum()),
            static_mapping_precision_pct=round(precision, 1),
            ghost_cells_unfiltered=ghost_unfiltered,
            ghost_cells_filtered=ghost_filtered,
            ghost_suppression_rate_pct=suppression_pct,
            ghost_baseline_available=ghost_unfiltered > 0,
            relocation_events_detected=self.relocation_detected_total,
            dynamic_counts=dict(
                tracked_total=len(tracks),
                tracked_person=person_tracked,
                tracked_cart=cart_tracked,
                configured_person=sum(a['kind'] == 'person' for a in self.layout['actors']),
                configured_cart=sum(a['kind'] == 'cart' for a in self.layout['actors']),
                movable_obstacles=len(movable_status),
            ),
            structure_inventory=inventory,
            dynamic_ledger=dynamic_ledger,
            movable_obstacles=movable_status,
            layer_overlays=dict(
                bounds=self.bounds,
                resolution=self.resolution,
                structures=structure_overlays,
                fixed_obstacles=fixed_overlays,
                movable_obstacles=movable_status,
                added_cells_xy=(changes or {}).get('highlight_added_xy', []),
                cleared_cells_xy=(changes or {}).get('highlight_cleared_xy', []),
                grid_shape=list(occ_static.shape),
                occupancy_runs=self._occupancy_runs(occ_static, active_movable_mask),
            ),
        )
        self.previous_occupancy = occ_static.copy()
        self.last_summary = summary
        return summary, ghost_unfiltered_mask

    def _occupancy_runs(self, occupancy, movable_mask):
        """Compact measured cells by semantic layer; reference polygons are never filled as observations."""
        labels = np.zeros(occupancy.shape, np.uint8)
        labels[(occupancy >= 0) & (occupancy <= 60)] = 1
        occupied = occupancy > 60
        labels[occupied] = 2
        fixed_near = cv2.dilate(self.ref_fixed.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        labels[occupied & fixed_near] = 3
        labels[occupied & movable_mask] = 4
        runs = []
        for row, data in enumerate(labels):
            starts = np.r_[0, np.flatnonzero(np.diff(data)) + 1]
            ends = np.r_[starts[1:], len(data)]
            runs.extend([row, int(start), int(end - start), int(data[start])]
                        for start, end in zip(starts, ends) if data[start])
        return runs

    def export_report(self, scene, history):
        return dict(
            environment='modeling',
            scene=scene,
            scenario_profile=self.layout.get('scenario_profile', {}),
            evaluation_basis=dict(reference='scene_reference.json authored geometry surfaces',
                                  static_recall='All reference surface cells, one-cell alignment tolerance',
                                  ghost_comparison='Identical map parameters; only dynamic masking differs',
                                  relocation='Count once per scheduled transition after measured occupancy evidence'),
            map_bounds=self.bounds,
            map_resolution=self.resolution,
            observed_cells=self.last_summary.get('observed_cells', 0),
            observed_area_m2=self.last_summary.get('observed_area_m2', 0.0),
            static_structure_consistency_pct=self.last_summary.get('static_structure_consistency_pct', 0.0),
            static_mapping_recall_pct=self.last_summary.get('static_mapping_recall_pct', 0.0),
            static_mapping_precision_pct=self.last_summary.get('static_mapping_precision_pct', 0.0),
            mean_consistency_pct=round(float(np.mean(self.consistency_history)), 2) if self.consistency_history else 0.0,
            mean_recall_pct=round(float(np.mean(self.recall_history)), 2) if self.recall_history else 0.0,
            ghost_cells_unfiltered=self.last_summary.get('ghost_cells_unfiltered', 0),
            ghost_cells_filtered=self.last_summary.get('ghost_cells_filtered', 0),
            ghost_suppression_rate_pct=self.last_summary.get('ghost_suppression_rate_pct', 0.0),
            mean_ghost_suppression_rate_pct=round(float(np.mean(self.suppression_history)), 2) if self.suppression_history else self.last_summary.get('ghost_suppression_rate_pct', 0.0),
            temporal_changes=dict(
                total_events=history.total_events,
                total_added_cells=history.total_added_cells,
                total_cleared_cells=history.total_cleared_cells,
                unique_changed_cells=int(history.changed_ever.sum()),
                relocation_events_detected=self.relocation_detected_total,
            ),
            dynamic_counts=self.last_summary.get('dynamic_counts', {}),
            movable_obstacles=self.last_summary.get('movable_obstacles', []),
            structure_inventory_summary=dict(
                total_objects=len(self.last_summary.get('structure_inventory', [])),
                mapped_objects=sum(i['status'] == '已建图' for i in self.last_summary.get('structure_inventory', [])),
                partial_objects=sum(i['status'] == '部分观测' for i in self.last_summary.get('structure_inventory', [])),
            ),
            structure_inventory=self.last_summary.get('structure_inventory', []),
            dynamic_ledger=self.last_summary.get('dynamic_ledger', []),
            layers=self.last_summary.get('layer_overlays', {}),
            recent_events=history.recent,
        )
