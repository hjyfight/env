"""Temporal environment changes derived from estimated tracks, occupancy flips, and movable obstacles."""
import numpy as np


class SceneHistory:
    def __init__(self, shape, bounds=None, resolution=0.15):
        self.shape = shape
        self.bounds = bounds
        self.resolution = resolution
        self.occupied = np.zeros(shape, dtype=bool)
        self.changed_ever = np.zeros(shape, dtype=bool)
        self.added_ttl = np.zeros(shape, dtype=np.int16)
        self.cleared_ttl = np.zeros(shape, dtype=np.int16)
        self.anchors = {}
        self.prev_movable_states = {}
        self.prev_movable_positions = {}
        self.detected_movable_states = {}
        self.total_events = 0
        self.total_added_cells = 0
        self.total_cleared_cells = 0
        self.recent = []
        self.last_changes = {}

    def _coords_from_mask(self, mask, limit=260):
        if self.bounds is None:
            return []
        rows, cols = np.where(mask)
        if not len(rows):
            return []
        step = max(1, int(np.ceil(len(rows) / limit)))
        xs = self.bounds[0] + (cols[::step] + 0.5) * self.resolution
        ys = self.bounds[2] + (rows[::step] + 0.5) * self.resolution
        return [[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)]

    def update(self, occupancy, tracks, t, movable_status=None):
        newly_occupied = (occupancy > 65) & ~self.occupied
        newly_cleared = self.occupied & (occupancy >= 0) & (occupancy < 35)
        added = int(newly_occupied.sum())
        cleared = int(newly_cleared.sum())
        self.changed_ever |= newly_occupied | newly_cleared
        self.total_added_cells += added
        self.total_cleared_cells += cleared

        # Maintain short visual persistence window so temporal red/green changes remain clearly readable.
        self.added_ttl = np.maximum(0, self.added_ttl - 1)
        self.cleared_ttl = np.maximum(0, self.cleared_ttl - 1)
        self.added_ttl[newly_occupied] = 18
        self.cleared_ttl[newly_cleared] = 18
        self.cleared_ttl[newly_occupied] = 0
        self.added_ttl[newly_cleared] = 0

        self.occupied |= newly_occupied
        self.occupied &= ~newly_cleared
        events = []

        # Aggregate meaningful spatial occupancy change events (skip tiny 1-cell noise).
        if added >= 4:
            events.append(dict(time=t, event='occupancy_added', id='MAP', kind='structure', cells=added, label=f'新增占据 {added} 格'))
        if cleared >= 3:
            events.append(dict(time=t, event='occupancy_cleared', id='MAP', kind='structure', cells=cleared, label=f'清空恢复 {cleared} 格'))

        # Detect movable obstacle state transitions.
        for item in (movable_status or []):
            name = item['name']
            state_idx = item['active_state_index']
            prev = self.prev_movable_states.get(name)
            prior_xy = self.prev_movable_positions.get(name)
            if prev is not None and prev != state_idx and prior_xy is not None and np.linalg.norm(
                    np.asarray(prior_xy) - item['active_xy']) > .05:
                self.detected_movable_states.pop(name, None)
                events.append(dict(
                    time=t,
                    event='obstacle_scheduled',
                    id=item.get('label', name),
                    kind='movable_obstacle',
                    position=item['active_xy'],
                    zone=item.get('active_zone', ''),
                    label=f"{item.get('label', name)} 执行移位，等待占据证据",
                ))
            self.prev_movable_states[name] = state_idx
            self.prev_movable_positions[name] = item['active_xy']
            if item.get('detected_state_flip') and self.detected_movable_states.get(name) != state_idx:
                self.detected_movable_states[name] = state_idx
                events.append(dict(time=t, event='obstacle_relocated', id=item.get('label', name),
                                   kind='movable_obstacle', position=item['active_xy'],
                                   label=f"{item.get('label', name)} 已观测占据翻转"))

        ids = {tr['id'] for tr in tracks}
        for tr in tracks:
            if not tr['observed']:
                continue
            pos = np.array(tr['position'])
            prior = self.anchors.get(tr['id'])
            event = None
            if prior is None:
                event = 'appeared'
            elif np.linalg.norm(pos - prior) > .15:
                event = 'moved'
            if event:
                events.append(dict(time=t, event=event, id=tr['id'], kind=tr['kind'], position=pos.tolist()))
                self.anchors[tr['id']] = pos
        for identity in list(self.anchors):
            if identity not in ids:
                events.append(dict(time=t, event='lost', id=identity, position=self.anchors.pop(identity).tolist()))

        self.total_events += len(events)
        self.recent = (self.recent + events)[-20:]
        self.last_changes = dict(time=t, new_occupied_cells=added, cleared_cells=cleared, events=events)
        return dict(
            new_occupied_cells=added,
            cleared_cells=cleared,
            total_added_cells=self.total_added_cells,
            total_cleared_cells=self.total_cleared_cells,
            unique_changed_cells=int(self.changed_ever.sum()),
            total_events=self.total_events,
            recent_events=self.recent.copy(),
            highlight_added_xy=self._coords_from_mask(self.added_ttl > 0),
            highlight_cleared_xy=self._coords_from_mask(self.cleared_ttl > 0),
        )
