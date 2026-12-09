"""2D ResNet50/U-Net grid-guided NRRT*, adapted from NRRTStarGNG2D."""
import numpy as np
from datasets.grid_map import GridMap
from path_planning_classes.rrt_star_2d import RRTStar2D


class NRRTStarGNG2D(RRTStar2D):
    def __init__(self, x_start, x_goal, step_len, iter_max, env, gng_wrapper,
                 neural_sample_rate=0.5, neural_probability_threshold=0.5,
                 dynamic_neural_threshold=False):
        if not 0 <= neural_sample_rate <= 1:
            raise ValueError('neural sample rate must be between 0 and 1')
        if not 0 <= neural_probability_threshold <= 1:
            raise ValueError('neural probability threshold must be between 0 and 1')
        if dynamic_neural_threshold and not neural_sample_rate:
            raise ValueError('Dynamic neural threshold requires a positive neural sample rate')
        self.neural_sample_rate = neural_sample_rate
        self.neural_probability_threshold = neural_probability_threshold
        self.dynamic_neural_threshold = bool(dynamic_neural_threshold)
        self.dynamic_threshold_candidate_count = 0
        self.threshold_source = 'manual'
        self._threshold_initialized = False
        self._guidance_ready = False
        self._probability_grid = None
        self.pruned_vertices = 0
        self.invalidated_solutions = 0
        super().__init__(x_start, x_goal, step_len, iter_max, env)
        self.guidance = np.empty((0, 2))
        self.neural_mask = np.zeros_like(env.valid_mask)
        self.path_score = None
        self.neural_samples = 0
        self.uniform_samples = 0
        self.skipped_neural_samples = 0
        self.gng_wrapper = gng_wrapper
        if neural_sample_rate:
            if gng_wrapper is None:
                raise ValueError('NRRT* requires a neural wrapper when the sample rate is positive')
            self.update_guidance(env)

    def update_guidance(self, env):
        """Threshold the same probabilities displayed by the GUI into targets."""
        had_solution = self._guidance_ready and self.search_goal_parent() is not None
        _, _, scores = self.gng_wrapper.classify_path_points(
            env.binary_mask, self.x_start.astype(int), self.x_goal.astype(int))
        scores = np.asarray(scores)
        if scores.shape != env.binary_mask.shape:
            raise ValueError('Network heatmap dimensions do not match the map')
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError('Network returned invalid probabilities')
        if not self._threshold_initialized:
            if self.dynamic_neural_threshold:
                candidates = scores[scores > 0.10]
                self.dynamic_threshold_candidate_count = int(candidates.size)
                if candidates.size:
                    self.neural_probability_threshold = float(np.median(candidates))
                    self.threshold_source = 'initial_median'
                else:
                    self.threshold_source = 'manual_fallback'
            self._threshold_initialized = True
        # Use probabilities directly so thresholds below the wrapper's argmax
        # cutoff can admit pixels too. Physical clearance/ellipse still apply.
        self.neural_mask = (scores >= self.neural_probability_threshold) & env.valid_mask
        self.guidance = np.flip(np.argwhere(self.neural_mask), axis=1).astype(float)
        self.path_score = scores
        self._guidance_ready = True
        if self.neural_sample_rate == 1:
            probability_mask = scores >= self.neural_probability_threshold
            self._probability_grid = GridMap(probability_mask) if np.any(probability_mask) else None
            self._prune_invalid_branches()
            if had_solution and self.search_goal_parent() is None:
                self.invalidated_solutions += 1

    def is_collision(self, start, end):
        if super().is_collision(start, end):
            return True
        if self._guidance_ready and self.neural_sample_rate == 1:
            return self._probability_grid is None or self._probability_grid.is_collision(start, end)
        return False

    def _prune_invalid_branches(self):
        """Retain only branches connected to the root through qualifying pixels.

        Parents may have higher indices after rewiring, so traverse children
        before compacting the surviving vertices and remapping their parents.
        The root stays allocated even when its probability prevents expansion.
        """
        count = self.num_vertices
        parents = self.vertex_parents[:count].copy()
        children = [[] for _ in range(count)]
        for index in range(1, count):
            children[parents[index]].append(index)
        valid = np.zeros(count, dtype=bool)
        valid[0] = not self.is_collision(self.x_start, self.x_start)
        pending = [0] if valid[0] else []
        while pending:
            parent = pending.pop()
            for index in children[parent]:
                if not self.is_collision(self.vertices[parent], self.vertices[index]):
                    valid[index] = True
                    pending.append(index)
        survivors = np.flatnonzero(valid) if valid[0] else np.array([0])
        remap = np.full(count, -1, dtype=int)
        remap[survivors] = np.arange(len(survivors))
        self.vertices[:len(survivors)] = self.vertices[survivors]
        self.vertex_parents[:len(survivors)] = remap[parents[survivors]]
        self.num_vertices = len(survivors)
        self.pruned_vertices += count-self.num_vertices
        self.goal_candidates = {index for index in range(self.num_vertices)
                                if self.in_goal_region(self.vertices[index])}
        parent = self.search_goal_parent()
        self.path = np.empty((0, 2)) if parent is None else self.extract_path(parent)

    def generate_random_node(self):
        """Choose a source; return None when a neural selection has no target."""
        if self.neural_sample_rate and np.random.random() < self.neural_sample_rate:
            if not len(self.guidance):
                # Preserve the requested source mixture. In particular, rate=1
                # must never silently turn into uniform free-space sampling.
                self.skipped_neural_samples += 1
                return None
            self.neural_samples += 1
            return self.guidance[np.random.randint(len(self.guidance))]
        self.uniform_samples += 1
        return self.env.sample_free()

