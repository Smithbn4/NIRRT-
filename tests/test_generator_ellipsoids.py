"""Contained training ellipses, paired labels, and generated dataset loading."""
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

import generate_random_world_env_2d as generator
import plan
from datasets.grid_map import GridMap, load_binary_map
from path_planning_utils.informed import InformedGridMap
from unet.image_dataset import ImageDataset


class TrainingEllipseTests(unittest.TestCase):
    def test_mask_retains_obstacles_fits_border_and_has_valid_astar_label(self):
        original = np.ones((60, 80), dtype=np.uint8)
        original[22:38, 38:42] = 0
        start, goal = (20, 20), (60, 40)
        path, _ = generator.generate_astar_path(original, start, goal, clearance=1)
        self.assertIsNotNone(path)
        random.seed(3)
        result = generator.generate_ellipsoid_map(original, start, goal, path, 1, 0.1, 0.2, 2)
        self.assertIsNotNone(result)
        mask, label, _, metadata = result
        region = InformedGridMap(GridMap(original, 1), start, goal, metadata['current_cost'])
        np.testing.assert_array_equal(mask, original*region.ellipse_mask)
        boundary = region.boundary_points(1001)
        self.assertTrue(np.all(boundary >= -1e-8))
        self.assertTrue(np.all(boundary <= np.array([79, 59])+1e-8))
        self.assertGreaterEqual(metadata['minor_radius'], 2)
        self.assertGreaterEqual(metadata['slack_fraction'], 0.1-1e-10)
        self.assertLessEqual(metadata['slack_fraction'], 0.2+1e-10)
        self.assertLessEqual(metadata['current_cost'], metadata['border_cost_limit'])
        self.assertLessEqual(metadata['masked_astar_length'], metadata['current_cost']+1e-9)
        self.assertEqual(label[0], start)
        self.assertEqual(label[-1], goal)
        checker = GridMap(region.valid_mask)
        self.assertTrue(all(not checker.is_collision(a, b) for a, b in zip(label[:-1], label[1:])))
        self.assertTrue(np.all(mask[original == 0] == 0))

    def test_border_incompatible_query_is_rejected(self):
        binary = np.ones((30, 60), np.uint8)
        start, goal = (1, 1), (58, 28)
        path, _ = generator.generate_astar_path(binary, start, goal, 0)
        self.assertIsNone(generator.generate_ellipsoid_map(binary, start, goal, path, clearance=0))

    def test_identical_endpoints_are_rejected_as_training_ellipses(self):
        self.assertIsNone(generator.generate_ellipsoid_map(np.ones((30, 30)), (10, 10), (10, 10), [(10, 10)]))

    def generate_dataset(self, root, fraction):
        config = dict(env_height=48, env_width=64, rectangle_width_range=[3, 6], circle_radius_range=[2, 3],
                      num_rectangles_range=[0, 1], num_circles_range=[0, 1], path_clearance=1,
                      start_goal_dim_distance_limit=6, start_goal_sampling_attempt_count=100,
                      num_samples_per_env=2, train_env_size=4, val_env_size=2, test_env_size=2)
        config_path = root/'config.yml'
        config_path.write_text(yaml.safe_dump(config))
        output = root/'dataset'
        argv = ['generate', '--config', str(config_path), '--output', str(output),
                '--ellipsoid-fraction', str(fraction), '--seed', '37']
        with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
            generator.main()
        return output

    def test_generated_mixture_and_query_labels_load_for_training(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.generate_dataset(Path(directory), 0.5)
            for split, expected in [('train', 2), ('val', 1), ('test', 1)]:
                envs = json.loads((output/split/'envs.json').read_text())
                self.assertEqual(sum(env['ellipsoid_masked'] for env in envs), expected)
                dataset = ImageDataset(output, split)
                self.assertEqual(len(dataset), len(envs)*2)
                for sample in dataset.samples:
                    index, query, start, goal, _ = sample
                    image = dataset.occupancy_for(sample)
                    inputs, labels, token = dataset[dataset.samples.index(sample)]
                    self.assertEqual(token, '{}_{}'.format(index, query))
                    self.assertEqual(tuple(inputs.shape), (3, 64, 64))
                    if envs[index]['ellipsoid_masked']:
                        metadata = envs[index]['ellipses'][query]
                        original = load_binary_map(output/split/'env_imgs'/'{}.png'.format(index))
                        region = InformedGridMap(GridMap(original, 1), start, goal, metadata['current_cost'])
                        np.testing.assert_array_equal(image, region.binary_mask)
                        self.assertTrue(np.all(labels[:48, :64].numpy()[image == 0] == 0))
                        self.assertGreater(int((labels == 1).sum()), 0)
                self.assertTrue(np.isfinite(dataset.class_weights()).all())

    def test_seed_reproduces_images_paths_and_ellipse_costs(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            first = self.generate_dataset(Path(one), 0.5)
            second = self.generate_dataset(Path(two), 0.5)
            for split in ('train', 'val', 'test'):
                envs = []
                for output in (first, second):
                    metadata = json.loads((output/split/'envs.json').read_text())
                    for env in metadata:
                        env.pop('astar_time')
                    envs.append(metadata)
                self.assertEqual(envs[0], envs[1])
                for filename in (first/split).rglob('*'):
                    if filename.is_file() and filename.suffix in ('.png', '.txt'):
                        self.assertEqual(filename.read_bytes(), (second/filename.relative_to(first)).read_bytes())

    def test_planning_cli_uses_query_mask_without_reinflating_ellipse_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.generate_dataset(Path(directory), 0.5)
            envs = json.loads((output/'train/envs.json').read_text())
            index = next(index for index, env in enumerate(envs) if env['ellipsoid_masked'])
            class Inspected(Exception):
                pass
            def inspect(grid, start, goal, **kwargs):
                expected = load_binary_map(output/'train/env_imgs'/envs[index]['query_images'][0])
                self.assertIsInstance(grid, InformedGridMap)
                np.testing.assert_array_equal(grid.binary_mask, expected)
                self.assertTrue(grid.is_valid(start))
                self.assertTrue(grid.is_valid(goal))
                self.assertEqual(grid.clearance, 1)
                raise Inspected()
            argv = ['plan', '--data-root', str(output), '--split', 'train',
                    '--sample', '{}_0'.format(index), '--clearance', '1']
            with patch('sys.argv', argv), patch('plan.prepare_planner', side_effect=inspect), \
                    self.assertRaises(Inspected):
                plan.main()

    def test_fraction_zero_preserves_legacy_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.generate_dataset(Path(directory), 0)
            envs = json.loads((output/'train/envs.json').read_text())
            self.assertTrue(all(not env['ellipsoid_masked'] for env in envs))
            self.assertTrue(all('query_images' not in env for env in envs))
            dataset = ImageDataset(output)
            self.assertEqual(dataset.query_images, {})
            self.assertEqual(len(list((output/'train/env_imgs').glob('*.png'))), 4)

    def test_invalid_fraction_is_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'invalid'
            with patch('sys.argv', ['generate', '--output', str(output), '--ellipsoid-fraction', '1.5']), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                generator.main()
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
