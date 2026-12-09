"""Optional informed refinement of the ResNet50/U-Net-guided NRRT* tree."""
import time
import numpy as np

from path_planning_classes.nrrt_star_gng_2d import NRRTStarGNG2D
from path_planning_utils.informed import InformedGridMap
from path_planning_utils.custom_map import integer


class NIRRTStarGNG2D(NRRTStarGNG2D):
    def __init__(self, x_start, x_goal, step_len, iter_max, env, gng_wrapper,
                 neural_sample_rate=0.5, refinement_callback=None, neural_probability_threshold=0.5,
                 refinement_interval=5, dynamic_neural_threshold=False):
        if not neural_sample_rate:
            raise ValueError('Ellipsoid refinement requires a positive neural sample rate')
        self.refinement_interval = integer(refinement_interval, 'Ellipse refresh interval', 1)
        self._next_refinement_iteration = None
        self.refinement_iterations = []
        self.original_env = env
        self.informed_env = None
        self.refinement_updates = 0
        self.refinement_seconds = 0.0
        self.refinement_callback = refinement_callback
        super().__init__(x_start, x_goal, step_len, iter_max, env, gng_wrapper,
                         neural_sample_rate, neural_probability_threshold, dynamic_neural_threshold)

    def nearest_vertex(self, target):
        if self.informed_env is None:
            return super().nearest_vertex(target)
        vertices = self.vertices[:self.num_vertices]
        distances = np.linalg.norm(vertices-target, axis=1)
        distances[~self.informed_env.contains(vertices)] = np.inf
        return int(np.argmin(distances))

    def search_goal_parent(self):
        parent = super().search_goal_parent()
        if parent is not None and self.neural_sample_rate == 1 and self.informed_env is not None:
            # A refreshed corridor may invalidate the incumbent. Retain its
            # informed cost bound while seeking a qualifying replacement.
            length = self.cost(parent)+np.linalg.norm(self.vertices[parent]-self.x_goal)
            if length > self.informed_env.best_length+1e-10:
                return None
        return parent

    def _on_solution_improvement(self, length):
        # The first feasible path starts informed sampling immediately. Later
        # improvements are accumulated until the next iteration checkpoint.
        if self.informed_env is None:
            self._refresh_informed_region(length)

    def _after_iteration(self):
        if self._next_refinement_iteration is None or self.iterations_run < self._next_refinement_iteration:
            return
        self._next_refinement_iteration = self.iterations_run+self.refinement_interval
        parent = self.search_goal_parent()
        if parent is None:
            return
        length = self.cost(parent)+np.linalg.norm(self.vertices[parent]-self.x_goal)
        if length < self.informed_env.best_length-1e-10:
            self._refresh_informed_region(length)

    def _refresh_informed_region(self, length):
        started = time.perf_counter()
        self.informed_env = InformedGridMap(self.original_env, self.x_start, self.x_goal, length)
        self.env = self.informed_env
        self.refinement_updates += 1
        self.refinement_iterations.append(self.iterations_run)
        self._next_refinement_iteration = self.iterations_run+self.refinement_interval
        # Publish the masked map and incumbent before starting another inference.
        if self.refinement_callback:
            self.refinement_callback(self, 'mask')
        self.update_guidance(self.informed_env)
        self.refinement_seconds += time.perf_counter()-started
        if self.refinement_callback:
            self.refinement_callback(self, 'guidance')
