"""Lidar occupancy evidence with dynamic-target masking and unfiltered ghost comparison."""
import cv2
import numpy as np


class OccupancyMap:
    def __init__(self, cfg, mask_dynamic=True, decay_tau=20.0):
        self.bounds = cfg['bounds']
        self.resolution = cfg['resolution']
        self.mask_dynamic = mask_dynamic
        self.decay_tau = decay_tau
        xmin, xmax, ymin, ymax = self.bounds
        self.grid = np.zeros((int(np.ceil((ymax - ymin) / self.resolution)), int(np.ceil((xmax - xmin) / self.resolution))), np.float32)
        self.observed = np.zeros_like(self.grid, dtype=bool)

    def cells(self, points):
        return np.floor((points[:, :2] - [self.bounds[0], self.bounds[2]]) / self.resolution).astype(int)

    def cell_to_world(self, row, col):
        x = self.bounds[0] + (col + 0.5) * self.resolution
        y = self.bounds[2] + (row + 0.5) * self.resolution
        return [round(float(x), 2), round(float(y), 2)]

    def update(self, points, origin, tracks, dt):
        p = points[(points[:, 2] > .12) & (points[:, 2] < 1.9)]
        if not len(p):
            return
        dynamic = np.zeros(len(p), bool)
        if self.mask_dynamic:
            for tr in tracks:
                dynamic |= np.linalg.norm(p[:, :2] - tr['position'], axis=1) < (.75 if tr['kind'] == 'cart' else .55)
        occupied = np.zeros_like(self.grid, np.uint8)
        free = np.zeros_like(self.grid, np.uint8)
        start = tuple(self.cells(np.array([origin]))[0])
        cells = self.cells(p)
        for end in np.unique(cells, axis=0):
            cv2.line(free, start, tuple(end), 1, 1)
        static_cells = cells[~dynamic]
        h, w = self.grid.shape
        valid = (static_cells[:, 0] >= 0) & (static_cells[:, 0] < w) & (static_cells[:, 1] >= 0) & (static_cells[:, 1] < h)
        static_cells = static_cells[valid]
        occupied[static_cells[:, 1], static_cells[:, 0]] = 1
        if self.decay_tau and self.decay_tau > 0:
            self.grid *= np.exp(-dt / self.decay_tau)
        # Keep identical evidence weights in both maps: the experimental variable is dynamic masking.
        free_dec = .30
        occ_inc = .65
        self.grid[(free == 1) & (occupied == 0)] -= free_dec
        self.grid[occupied == 1] += occ_inc
        self.observed |= (free | occupied).astype(bool)
        np.clip(self.grid, -4, 4, out=self.grid)

    def occupancy(self):
        values = np.rint(100 / (1 + np.exp(-self.grid))).astype(np.int8)
        values[~self.observed] = -1
        return values

    def image(self):
        image = np.full((*self.grid.shape, 3), [20, 29, 40], np.uint8)
        image[self.observed & (self.grid < -.1)] = [38, 55, 66]
        image[self.grid > .5] = [174, 204, 212]
        return np.flipud(image)


class DualOccupancyMapper:
    """Maintains both a dynamic-filtered static map and an unfiltered baseline map for ghost-suppression comparison."""

    def __init__(self, cfg):
        self.static_map = OccupancyMap(cfg, mask_dynamic=True, decay_tau=None)
        self.unfiltered_map = OccupancyMap(cfg, mask_dynamic=False, decay_tau=None)

    def update(self, points, origin, tracks, dt):
        self.static_map.update(points, origin, tracks, dt)
        self.unfiltered_map.update(points, origin, [], dt)

    def render_ghost_comparison(self, ghost_mask_unfiltered, tracks, robot_xy, suppression_pct=None):
        """Render side-by-side comparison: raw unfiltered (ghosts in orange) vs dynamic-filtered static map."""
        raw_img = self.unfiltered_map.image().copy()
        clean_img = self.static_map.image().copy()
        if ghost_mask_unfiltered is not None and ghost_mask_unfiltered.shape == self.unfiltered_map.grid.shape:
            ghost_vis = np.flipud(ghost_mask_unfiltered)
            raw_img[ghost_vis] = [245, 112, 72]  # vivid orange-red dynamic ghost cells

        panel_w, panel_h = 460, 320
        left = cv2.resize(raw_img, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
        right = cv2.resize(clean_img, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)

        bounds = self.static_map.bounds

        def to_px(xy):
            u = int(np.clip((xy[0] - bounds[0]) / (bounds[1] - bounds[0]) * panel_w, 0, panel_w - 1))
            v = int(np.clip((bounds[3] - xy[1]) / (bounds[3] - bounds[2]) * panel_h, 0, panel_h - 1))
            return (u, v)

        # Overlay current robot & dynamic targets cleanly on the filtered panel to show dynamic separation.
        for tr in tracks:
            col = (75, 185, 255) if tr['kind'] == 'person' else (255, 170, 75)
            if len(tr.get('history', [])) > 1:
                pts = np.array([to_px(p) for p in tr['history'][-25:]], np.int32)
                cv2.polylines(right, [pts], False, col, 1, cv2.LINE_AA)
            cv2.circle(right, to_px(tr['position']), 4, col, -1)
        if robot_xy is not None:
            cv2.circle(left, to_px(robot_xy), 4, (255, 238, 130), -1)
            cv2.circle(right, to_px(robot_xy), 4, (110, 240, 185), -1)

        header_h = 34
        gap = 12
        canvas = np.full((panel_h + header_h + 10, panel_w * 2 + gap + 20, 3), [14, 22, 30], np.uint8)
        canvas[header_h:header_h + panel_h, 10:10 + panel_w] = left
        canvas[header_h:header_h + panel_h, 10 + panel_w + gap:10 + panel_w * 2 + gap] = right
        cv2.rectangle(canvas, (10, header_h), (10 + panel_w - 1, header_h + panel_h - 1), (48, 70, 82), 1)
        cv2.rectangle(canvas, (10 + panel_w + gap, header_h), (10 + panel_w * 2 + gap - 1, header_h + panel_h - 1), (56, 108, 92), 1)
        cv2.putText(canvas, 'RAW LIDAR MAP (ORANGE = DYNAMIC GHOSTS)', (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 155, 120), 1, cv2.LINE_AA)
        right_label = 'STATIC-DYNAMIC SEPARATED MAP'
        if suppression_pct is not None:
            right_label += f'  [SUPPRESS: {suppression_pct:.1f}%]'
        cv2.putText(canvas, right_label, (14 + panel_w + gap, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (128, 228, 190), 1, cv2.LINE_AA)
        return canvas
