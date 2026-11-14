"""Lidar occupancy evidence with temporal decay and tracked-object masking."""
import cv2
import numpy as np

class OccupancyMap:
    def __init__(self, cfg):
        self.bounds = cfg['bounds']; self.resolution = cfg['resolution']
        xmin, xmax, ymin, ymax = self.bounds
        self.grid = np.zeros((int(np.ceil((ymax-ymin)/self.resolution)), int(np.ceil((xmax-xmin)/self.resolution))), np.float32)
        self.observed = np.zeros_like(self.grid, dtype=bool)

    def cells(self, points):
        return np.floor((points[:, :2] - [self.bounds[0], self.bounds[2]]) / self.resolution).astype(int)

    def update(self, points, origin, tracks, dt):
        p = points[(points[:, 2] > .12) & (points[:, 2] < 1.9)]
        dynamic = np.zeros(len(p), bool)
        for tr in tracks:
            dynamic |= np.linalg.norm(p[:, :2] - tr['position'], axis=1) < (.75 if tr['kind'] == 'cart' else .5)
        occupied = np.zeros_like(self.grid, np.uint8)
        free = np.zeros_like(self.grid, np.uint8)
        start = tuple(self.cells(np.array([origin]))[0])
        cells = self.cells(p)
        # Use all occupied endpoints, unique cells for free-space ray traversal.
        for end in np.unique(cells, axis=0):
            cv2.line(free, start, tuple(end), 1, 1)
        static_cells = cells[~dynamic]
        h, w = self.grid.shape
        valid = (static_cells[:, 0] >= 0) & (static_cells[:, 0] < w) & (static_cells[:, 1] >= 0) & (static_cells[:, 1] < h)
        static_cells = static_cells[valid]
        occupied[static_cells[:, 1], static_cells[:, 0]] = 1
        # Half-life ~14 seconds keeps frequently observed structure and removes ghosts.
        self.grid *= np.exp(-dt/20)
        self.grid[(free == 1) & (occupied == 0)] -= .30
        self.grid[occupied == 1] += .65
        self.observed |= (free | occupied).astype(bool)
        np.clip(self.grid, -4, 4, out=self.grid)

    def occupancy(self):
        values = np.rint(100 / (1 + np.exp(-self.grid))).astype(np.int8)
        values[~self.observed] = -1
        return values

    def image(self):
        image = np.full((*self.grid.shape, 3), [24, 33, 45], np.uint8)
        image[self.observed & (self.grid < -.1)] = [42, 59, 69]
        image[self.grid > .5] = [167, 191, 196]
        return np.flipud(image)
