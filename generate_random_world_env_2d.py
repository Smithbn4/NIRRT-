"""Generate 2D rectangle/circle maps with A* path labels (adapted from NIRRT*)."""
import argparse
import json
import random
import time
from pathlib import Path
import cv2
import numpy as np
import yaml
from path_planning_utils.Astar_with_clearance import generate_start_goal_points, AStar
from project_config import ROOT
from datasets.grid_map import GridMap
from path_planning_utils.informed import InformedGridMap


def generate_ellipsoid_map(binary, start, goal, reference_path, clearance=3,
                            slack_min=0.01, slack_max=0.30, min_minor_radius=2):
    """Create a contained, query-specific informed mask and recompute its label.

    Slack is a fraction of the reference A* length. Physical clearance is
    applied once, without inflating the artificial ellipse boundary.
    Return None when the border/slack constraints or raster connectivity fail.
    """
    start_array, goal_array = np.asarray(start, float), np.asarray(goal, float)
    delta = goal_array-start_array
    distance = float(np.linalg.norm(delta))
    reference_length = float(np.linalg.norm(np.diff(np.asarray(reference_path, float), axis=0), axis=1).sum())
    if reference_length <= 0:
        return None
    height, width = binary.shape
    center = (start_array+goal_array)/2
    margins = np.minimum(center, np.array([width-1, height-1])-center)
    # Axis-aligned half extents of the rotated ellipse are
    # sqrt(C^2-delta_y^2)/2 and sqrt(C^2-delta_x^2)/2.
    border_limit = float(min(np.hypot(2*margins[0], delta[1]),
                             np.hypot(2*margins[1], delta[0])))
    lower = max(reference_length*(1+slack_min), np.hypot(distance, 2*min_minor_radius))
    upper = min(reference_length*(1+slack_max), border_limit)
    if lower > upper:
        return None
    cost = random.uniform(float(lower), float(upper))
    region = InformedGridMap(GridMap(binary, clearance), start, goal, cost)
    path, elapsed = generate_astar_path(region.valid_mask, start, goal, clearance=0)
    if path is None:
        return None
    masked_length = float(np.linalg.norm(np.diff(np.asarray(path, float), axis=0), axis=1).sum())
    if masked_length > cost+1e-9:
        return None
    metadata = dict(euclidean_distance=distance, reference_astar_length=reference_length,
                    current_cost=cost, slack=cost-reference_length,
                    slack_fraction=(cost-reference_length)/reference_length,
                    border_cost_limit=border_limit, major_radius=region.major_radius,
                    minor_radius=region.minor_radius, angle_radians=region.angle,
                    center=region.center.tolist(), masked_astar_length=masked_length)
    return region.binary_mask, path, elapsed, metadata

def generate_env(
    img_height,
    img_width,
    rectangle_width_range,
    circle_radius_range,
    num_rectangles_range,
    num_circles_range,
):
    env_img = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
    env_dims = (img_height, img_width)
    num_rectangles = random.randint(num_rectangles_range[0], num_rectangles_range[1])
    num_circles = random.randint(num_circles_range[0], num_circles_range[1])
    rectangle_obstacles = []
    circle_obstacles = []
    # Draw random black rectangles
    for i in range(num_rectangles):
        x = random.randint(0, img_width)
        y = random.randint(0, img_height)
        w = random.randint(rectangle_width_range[0], rectangle_width_range[1])
        h = random.randint(rectangle_width_range[0], rectangle_width_range[1])
        cv2.rectangle(env_img, (x, y), (x + w, y + h), (0, 0, 0), -1)
        rectangle_obstacles.append([x,y,w,h])
    # Draw random circular disks
    for i in range(num_circles):
        x = random.randint(0, img_width)
        y = random.randint(0, img_height)
        r = random.randint(circle_radius_range[0], circle_radius_range[1])
        cv2.circle(env_img, (x, y), r, (0, 0, 0), -1)
        circle_obstacles.append([x,y,r])
    
    binary_env = np.zeros(env_dims).astype(int)
    binary_env[env_img[:,:,0]!=0]=1

    return env_img, binary_env, env_dims, rectangle_obstacles, circle_obstacles

def generate_astar_path(
    binary_env,
    s_start,
    s_goal,
    clearance=3,
):
    start_time = time.time()
    astar = AStar(s_start, s_goal, binary_env, clearance, "euclidean")
    path, visited = astar.searching()
    path = astar.get_path_from_start_to_goal(path) # list of tuples
    path_success = astar.check_success(path)
    exec_time = time.time() - start_time
    if path_success:
        return path, exec_time
    else:
        return None, exec_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'env_configs/random_2d.yml')
    parser.add_argument('--output', type=Path, default=ROOT/'data/generated_random_2d')
    parser.add_argument('--train-envs', type=int)
    parser.add_argument('--val-envs', type=int)
    parser.add_argument('--test-envs', type=int)
    parser.add_argument('--samples-per-env', type=int)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--max-attempts-per-env', type=int, default=100)
    parser.add_argument('--ellipsoid-fraction', type=float,
                         help='Fraction of maps per split to mask (default config: 0.5; 0 disables masking)')
    parser.add_argument('--ellipsoid-slack-min', type=float,
                         help='Minimum extra cost as a fraction of A* path length (default config: 0.01)')
    parser.add_argument('--ellipsoid-slack-max', type=float,
                         help='Maximum extra cost as a fraction of A* path length, capped by map borders (default config: 0.30)')
    parser.add_argument('--ellipsoid-min-minor-radius', type=float,
                         help='Minimum ellipse minor radius in pixels (default config: 2)')
    parser.add_argument('--ellipsoid-query-attempts', type=int,
                         help='Maximum endpoint/ellipse attempts per masked query before retrying the map (default config: 50)')
    args = parser.parse_args()
    with args.config.expanduser().open() as stream:
        config = yaml.safe_load(stream)
    for name, default in [('ellipsoid_fraction', 0.5), ('ellipsoid_slack_min', 0.01),
                           ('ellipsoid_slack_max', 0.30), ('ellipsoid_min_minor_radius', 2.0),
                           ('ellipsoid_query_attempts', 50)]:
        override = getattr(args, name)
        config[name] = override if override is not None else config.get(name, default)
    if not 0 <= config['ellipsoid_fraction'] <= 1:
        parser.error('ellipsoid fraction must be between 0 and 1')
    if not (np.isfinite([config['ellipsoid_slack_min'], config['ellipsoid_slack_max']]).all()
            and 0 <= config['ellipsoid_slack_min'] <= config['ellipsoid_slack_max']):
        parser.error('ellipsoid slack fractions must be finite, nonnegative, and min <= max')
    if not np.isfinite(config['ellipsoid_min_minor_radius']) or config['ellipsoid_min_minor_radius'] <= 0:
        parser.error('ellipsoid minimum minor radius must be finite and positive')
    if config['ellipsoid_query_attempts'] < 1:
        parser.error('ellipsoid query attempts must be positive')
    for mode in ['train', 'val', 'test']:
        override = getattr(args, mode+'_envs')
        if override is not None:
            config[mode+'_env_size'] = override
        if config[mode+'_env_size'] < 0:
            parser.error('map counts must be nonnegative')
    if args.samples_per_env is not None:
        config['num_samples_per_env'] = args.samples_per_env
    if config['num_samples_per_env'] < 1 or args.max_attempts_per_env < 1:
        parser.error('samples per map and maximum attempts must be positive')
    if config['path_clearance'] < 0 or min(config['env_height'], config['env_width']) <= 2*config['path_clearance']:
        parser.error('map size must exceed twice the nonnegative clearance')
    if min(config['env_height'], config['env_width'])-2*config['path_clearance'] <= config['start_goal_dim_distance_limit']:
        parser.error('endpoint distance limit is too large for this map size and clearance')
    if config['ellipsoid_fraction'] and config['ellipsoid_min_minor_radius'] > (min(config['env_height'], config['env_width'])-1)/2:
        parser.error('ellipsoid minimum minor radius is too large to fit inside the map')
    random.seed(args.seed)
    np.random.seed(args.seed)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'generation_config.yml').write_text(yaml.safe_dump(dict(config, random_seed=args.seed)))
    for mode in ['train', 'val', 'test']:
        split = output/mode
        (split/'env_imgs').mkdir(parents=True)
        (split/'astar_paths').mkdir()
        environments = []
        attempts = 0
        wanted = config[mode+'_env_size']
        masked_count = int(wanted*config['ellipsoid_fraction']+0.5)
        masked_flags = [True]*masked_count+[False]*(wanted-masked_count)
        if 0 < masked_count < wanted:
            random.shuffle(masked_flags)
        while len(environments) < wanted:
            attempts += 1
            if attempts > max(1, wanted)*args.max_attempts_per_env:
                raise RuntimeError('Too many unsolvable or border-incompatible map attempts; reduce obstacles, clearance, endpoint separation, or ellipsoid minimum width/slack')
            masked = masked_flags[len(environments)]
            image, binary, dimensions, rectangles, circles = generate_env(
                config['env_height'], config['env_width'],
                config['rectangle_width_range'], config['circle_radius_range'],
                config['num_rectangles_range'], config['num_circles_range'])
            starts, goals, paths, timings = [], [], [], []
            query_masks, ellipses = [], []
            for _ in range(config['num_samples_per_env']):
                accepted = False
                for _attempt in range(config['ellipsoid_query_attempts'] if masked else 1):
                    start, goal = generate_start_goal_points(
                        binary, clearance=config['path_clearance'],
                        distance_lower_limit=config['start_goal_dim_distance_limit'],
                        max_attempt_count=config['start_goal_sampling_attempt_count'])
                    if start is None:
                        continue
                    path, elapsed = generate_astar_path(binary, start, goal, config['path_clearance'])
                    if path is None:
                        continue
                    if masked:
                        constrained = generate_ellipsoid_map(
                            binary, start, goal, path, config['path_clearance'],
                            config['ellipsoid_slack_min'], config['ellipsoid_slack_max'],
                            config['ellipsoid_min_minor_radius'])
                        if constrained is None:
                            continue
                        query_mask, path, elapsed, ellipse = constrained
                        query_masks.append(query_mask)
                        ellipses.append(ellipse)
                    accepted = True
                    break
                if not accepted:
                    break
                starts.append(start)
                goals.append(goal)
                paths.append(path)
                timings.append(elapsed)
            if len(paths) != config['num_samples_per_env']:
                continue
            index = len(environments)
            environment = dict(env_dims=dimensions, rectangle_obstacles=rectangles,
                               circle_obstacles=circles, start=starts, goal=goals,
                               astar_time=timings, ellipsoid_masked=masked)
            if masked:
                environment['query_images'] = ['{}_{}.png'.format(index, query) for query in range(len(paths))]
                environment['ellipses'] = ellipses
                for filename, query_mask in zip(environment['query_images'], query_masks):
                    if not cv2.imwrite(str(split/'env_imgs'/filename), (query_mask*255).astype(np.uint8)):
                        raise OSError('Unable to save masked map image')
            environments.append(environment)
            if not cv2.imwrite(str(split/'env_imgs'/'{}.png'.format(index)), image):
                raise OSError('Unable to save map image')
            for query, path in enumerate(paths):
                np.savetxt(str(split/'astar_paths'/'{}_{}.txt'.format(index, query)), path, fmt='%d', delimiter=',')
            (split/'envs.json').write_text(json.dumps(environments))
            print('{}: {}/{} maps'.format(mode, len(environments), wanted), flush=True)
        (split/'envs.json').write_text(json.dumps(environments))
    print('Dataset saved to {}'.format(output))


if __name__ == '__main__':
    main()
