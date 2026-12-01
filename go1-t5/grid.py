"""Online lidar occupancy grid and reachable frontier selection."""

from heapq import heappop, heappush

import numpy as np
from scipy import ndimage


class Grid:
    resolution = 0.05
    size = 1200
    origin = -size * resolution / 2

    def __init__(self):
        self.evidence = np.zeros((self.size, self.size), np.int8)
        self.bounds = [self.size, self.size, 0, 0]
        offsets = np.arange(-0.30, 0.31, self.resolution)
        disk = np.column_stack(tuple(a.ravel() for a in np.meshgrid(offsets, offsets)))
        self.robot_disk = disk[np.linalg.norm(disk, axis=1) <= 0.30]

    def cells(self, points):
        return np.floor((points - self.origin) / self.resolution).astype(np.int32)

    def centers(self, cells):
        return self.origin + (cells + 0.5) * self.resolution

    def indices(self, points):
        cells = self.cells(points.reshape(-1, 2))
        cells = cells[np.all((cells >= 0) & (cells < self.size), axis=1)]
        return np.unique(cells[:, 1] * self.size + cells[:, 0])

    def update(self, trunk, sensor, hits):
        if not len(hits):
            return
        rays = hits - sensor
        lengths = np.linalg.norm(rays, axis=1)
        unit = rays / lengths[:, None]
        distances = np.arange(0.0, lengths.max(), self.resolution * 0.75)
        # Leave a margin before each return so repeated scans do not erase walls.
        beam, step = np.nonzero(distances[None, :] < lengths[:, None] - 0.075)
        samples = sensor + unit[beam] * distances[step, None]
        occupied = self.indices(hits)
        free = np.setdiff1d(self.indices(np.concatenate((samples, trunk + self.robot_disk))), occupied,
                            assume_unique=True)
        evidence = self.evidence.ravel()
        evidence[free] = np.maximum(evidence[free] - 1, -12)
        evidence[occupied] = np.minimum(evidence[occupied] + 4, 18)
        cells = self.cells(np.vstack((trunk, hits)))
        low = np.maximum(cells.min(axis=0) - 24, 0)
        high = np.minimum(cells.max(axis=0) + 25, self.size)
        x0, y0, x1, y1 = self.bounds
        self.bounds = [min(x0, low[0]), min(y0, low[1]), max(x1, high[0]), max(y1, high[1])]

    def occupancy(self, window=None):
        data = self.evidence if window is None else self.evidence[window]
        result = np.full(data.shape, -1, np.int8)
        result[data < 0] = 0
        result[data >= 3] = 100
        return result

    def choose(self, position, goal, visited, allow_final=True, failed=()):
        """Return the final target when reachable, otherwise a safe observation pose."""
        x0, y0, x1, y1 = self.bounds
        if x1 <= x0 or y1 <= y0:
            return None, False
        data = self.evidence[y0:y1, x0:x1]
        offset = np.array([x0, y0])
        wall_distance = ndimage.distance_transform_edt(data < 3) * self.resolution
        free = (data < 0) & (wall_distance >= 0.24)
        components, _ = ndimage.label(free)
        start = tuple(map(int, self.cells(position) - offset))
        if not self.in_mask(free, start):
            candidates = np.column_stack(np.nonzero(free))[:, ::-1]
            if not len(candidates):
                return None, False
            distances = np.linalg.norm(self.centers(candidates + offset) - position, axis=1)
            nearest = np.argmin(distances)
            if distances[nearest] > 0.24:
                return None, False
            start = tuple(candidates[nearest])
        reachable = components == components[start[1], start[0]]
        gx, gy = self.cells(goal) - offset
        if self.in_mask(reachable, (gx, gy)):
            if allow_final:
                return goal, True
            # Try making progress towards a known goal before exploring another branch.
            for max_travel in (0.9, 0.55):
                step = self.approach(reachable, wall_distance, start, (gx, gy), max_travel)
                waypoint = self.centers(np.array(step) + offset)
                if (np.linalg.norm(waypoint - position) > 0.38
                        and np.linalg.norm(waypoint - goal) > 0.18
                        and all(np.linalg.norm(waypoint - point) > 0.55 for point in visited)
                        and all(np.linalg.norm(waypoint - point) > 0.25 for point in failed)):
                    return waypoint, False

        # Frontiers bordering unknown through free space, excluding margins around walls.
        unknown_distance = ndimage.distance_transform_edt(data != 0) * self.resolution
        frontier = reachable & (unknown_distance < 0.20)
        distance_to_frontier = ndimage.distance_transform_edt(~frontier) * self.resolution
        candidates = np.column_stack(np.nonzero(reachable & (distance_to_frontier < 0.65)))[:, ::-1]
        if not len(candidates) or not frontier.any():
            return None, False
        world = self.centers(candidates + offset)
        distance = np.linalg.norm(world - position, axis=1)
        valid = distance > 0.38
        for point in visited:
            valid &= np.linalg.norm(world - point, axis=1) > 0.62
        for point in failed:
            valid &= np.linalg.norm(world - point, axis=1) > 0.25
        if not valid.any():
            return None, False
        cx, cy = candidates.T
        score = (np.linalg.norm(world - goal, axis=1) + 0.22 * distance
                 - 0.20 * np.minimum(wall_distance[cy, cx], 0.65)
                 - 0.4 * np.minimum(unknown_distance[cy, cx], 0.4))
        # After a rejection, approach the boundary in a shorter step from known space.
        max_travel = 1.0 if failed else 2.5
        for index in np.argsort(np.where(valid, score, np.inf))[:40]:
            if not valid[index]:
                break
            end = tuple(candidates[index])
            step = self.approach(reachable, wall_distance, start, end, max_travel)
            waypoint = self.centers(np.array(step) + offset)
            if (all(np.linalg.norm(waypoint - point) > 0.55 for point in visited)
                    and all(np.linalg.norm(waypoint - point) > 0.25 for point in failed)):
                return waypoint, False
        return None, False

    @staticmethod
    def in_mask(mask, cell):
        x, y = cell
        return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]

    def approach(self, free, clearance, start, end, max_travel=2.5):
        """Find a waypoint within the travel limit on the known route."""
        queue = [(0.0, 0.0, start)]
        cost = {start: 0.0}
        previous = {}
        while queue:
            _, traveled, cell = heappop(queue)
            if traveled != cost[cell]:
                continue
            if cell == end:
                break
            x, y = cell
            for next_cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if not self.in_mask(free, next_cell):
                    continue
                nx, ny = next_cell
                step_cost = traveled + 1 + 0.2 / clearance[ny, nx]
                if step_cost < cost.get(next_cell, np.inf):
                    cost[next_cell] = step_cost
                    previous[next_cell] = cell
                    estimate = abs(nx - end[0]) + abs(ny - end[1])
                    heappush(queue, (step_cost + estimate, step_cost, next_cell))
        route = [end]
        while route[-1] != start:
            route.append(previous[route[-1]])
        return route[max(0, len(route) - 1 - round(max_travel / self.resolution))]
