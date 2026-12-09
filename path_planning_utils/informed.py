"""A start/goal ellipse and its occupancy mask for informed refinement."""
import math
import numpy as np

from datasets.grid_map import GridMap


class InformedGridMap(GridMap):
    """Restrict an original map to paths that can improve ``best_length``.

    The endpoints are the foci and the incumbent path length is the major-axis
    length. Physical obstacle clearance is retained; the artificial ellipse
    boundary is not inflated. Collision checks use the continuous, convex
    ellipse so raster rounding cannot invalidate a feasible incumbent path.
    """
    def __init__(self, original, start, goal, best_length):
        self.original = original
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        minimum = float(np.linalg.norm(self.goal-self.start))
        if not np.isfinite(best_length) or best_length < minimum-1e-9:
            raise ValueError('Ellipse length must be finite and at least the start/goal distance')
        self.best_length = max(float(best_length), minimum)
        self.center = (self.start+self.goal)/2
        self.major_radius = self.best_length/2
        self.minor_radius = math.sqrt(max(0, (self.best_length-minimum)*(self.best_length+minimum)))/2
        direction = self.goal-self.start
        self.angle = math.atan2(direction[1], direction[0])
        yy, xx = np.ogrid[:original.height, :original.width]
        distances = (np.hypot(xx-self.start[0], yy-self.start[1]) +
                     np.hypot(xx-self.goal[0], yy-self.goal[1]))
        self.ellipse_mask = distances <= self.best_length+self._tolerance
        super().__init__(original.binary_mask*self.ellipse_mask)
        self.clearance = original.clearance
        self.valid_mask &= original.valid_mask
        self.free_pixels = np.flip(np.argwhere(self.valid_mask), axis=1)
        if not len(self.free_pixels):
            raise ValueError('No free pixels remain within the ellipse')

    @property
    def _tolerance(self):
        return 1e-10*max(1, self.best_length)

    def contains(self, points):
        points = np.asarray(points, float)
        distances = (np.linalg.norm(points-self.start, axis=-1) +
                     np.linalg.norm(points-self.goal, axis=-1))
        return distances <= self.best_length+self._tolerance

    def is_valid(self, point):
        return bool(self.contains(point)) and self.original.is_valid(point)

    def is_collision(self, start, end):
        # Convexity keeps the entire straight edge inside if its ends are inside.
        return (not self.contains(start) or not self.contains(end) or
                self.original.is_collision(start, end))

    def boundary_points(self, count=181):
        angles = np.linspace(0, 2*np.pi, count)
        local = np.column_stack((self.major_radius*np.cos(angles),
                                 self.minor_radius*np.sin(angles)))
        cosine, sine = math.cos(self.angle), math.sin(self.angle)
        return self.center+local @ np.array([[cosine, sine], [-sine, cosine]])
