# ResNet NRRT*

A standalone 2D grid-based NRRT* project extracted and adapted from [tedhuang96/nirrt_star](https://github.com/tedhuang96/nirrt_star), local revision `285dd24`. It includes the ICRA 2024 ResNet50/U-Net checkpoint, the 2D image/A* training data, map generation, network training/evaluation, and planning on your own image maps.

By default this is **NRRT***: ResNet50 encodes a map and endpoint markers, a U-Net decoder predicts a path corridor, and RRT* mixes corridor samples with global free-space samples. Optional **ellipsoid neural refinement** adds an informed NIRRT* mode to this grid-based pipeline. The original PointNet-based NIRRT*/Neural Connect branches are outside this project.

## Clone from GitHub

Install [Git LFS](https://git-lfs.com/) before cloning to download the pretrained checkpoint:

```bash
git lfs install
git clone https://github.com/Smithbn4/NIRRT-.git
cd NIRRT-
git lfs pull
```

The repository includes the training dataset. The model checkpoint is stored with Git LFS.
Local training runs under `runs/` are excluded from Git. When available, this
checkout uses `runs/ellipse_training_01/best_unet.pt` by default; fresh clones
use the bundled `checkpoints/icra2024_resnet50_unet.pt` checkpoint instead.

## Tkinter custom-map GUI

From the copied `ResNet_NRRT_GUI` folder, launch:

```bash
cd "$HOME/Desktop/ResNet_NRRT_GUI"
/home/smithbn4/miniconda3/envs/pngenv/bin/python gui.py
```

With that environment activated, `python gui.py` also works. The GUI uses NumPy,
OpenCV, and Tkinter, and loads the supplied ResNet50/U-Net checkpoint through
PyTorch to guide planning. This interface compares **eight-neighbor A***,
**traditional RRT***, and **ResNet50/U-Net-guided NRRT*** (or **NIRRT*** with
ellipsoid refinement On), each in its own results column. Both the GUI and CLI
use `prepare_planner()` and `run_planner()` in `plan.py` for the neural pipeline;
the GUI also runs an independent `RRTStar2D` baseline without neural guidance or
ellipsoid masking. Tkinter needs a desktop display;
if creating a fresh conda environment without Tk support, install `tk` there.

1. Enter map width and height (each at least 2 pixels), start/goal x and y, and an
   optional clearance radius. There is no fixed map-size limit; available memory
   and search time limit practical sizes. Map dimensions and coordinates are integers.
2. Add obstacles, mixing rectangles and circles, with **no fixed obstacle-count limit**. Rectangles use
   their top-left x/y, length along x, and width along y. A rectangle at `(10, 20)`
   with length 5 and width 3 occupies x=10…14, y=20…22. Circles use center x/y and
   a positive integer radius; occupied pixels have centers within that radius.
   Every obstacle must fit entirely inside the map. Use Remove selected or Clear all
   to revise the list.
3. Click **Preview map** to inspect occupancy and endpoints, then **Solve all**.
   The origin is top-left, x increases rightward, and y increases downward. Start
   and goal must be free, including the requested square clearance margin.
4. The left view shows the original map, the A* path in dashed blue, and the
   traditional RRT* path in green. The right view shows the neural planner's red
   path and probability heatmap, plus its masked ellipse when refinement is On.
   All three start with the same full-resolution map, endpoints, and clearance;
   resizing the window only scales the display. A* runs first, then RRT*, then the
   neural planner. Completed results stay visible during later searches. Cancel
   stops the current search and retains completed results and any tree path found.

Traditional RRT* samples uniformly from the original map's free pixels and uses
the same step length and iteration budget as the neural planner. Each tree run
starts independently with the selected random seed, so adding the baseline does
not change the neural planner's seeded results. The RRT* column includes final
path length, first-solution and last-improvement times, search time, setup-inclusive
times, iterations, and uniform sample counts. Both tree planners search for the
full iteration budget by default. The convergence chart shows the neural planner.

### Exporting a map path to the Crazyflie

After **Solve all**, use **Crazyflie waypoint CSV** at the bottom of the scrollable
sidebar. Select the neural path (NRRT* or NIRRT*), traditional RRT*, or A*. Set
**Meters per pixel** to **0.01** for the physical map's **1 cm per pixel**. Set
**Start heading (deg)** to the Crazyflie's initial nose direction on the displayed
map: **0 = right (+X), 90 = up, 180 = left, -90 = down**. Heading describes how
the physical launch orientation corresponds to the map; it does not command a turn.

Click **Export waypoint CSV…** and save as
`ResNet_NRRT_GUI/crazyflie/map_waypoints.csv` (the dialog defaults to this folder).
The selected solver must have a complete, valid path.
The export keeps every path vertex in its original order and records the map
start, scale, and launch heading in the same file:

```csv
x,y,start_x,start_y,meters_per_pixel,start_heading_deg
15,20,15,20,0.01,0
65,20,15,20,0.01,0
65,70,15,20,0.01,0
```

All flight code now lives in [`crazyflie/`](crazyflie/) inside this project:

- `waypoint_csv.py`: CSV import/export and the forward/inverse coordinate transform.
- `waypoint.py`: telemetry connection and a proportional XY waypoint follower.
- `state_gui.py`: a small Tkinter window displaying the current estimated pose.

The follower visits CSV vertices in order, advancing when within **2 cm** of a
target, with horizontal speed capped at **0.15 m/s** and hover height **0.10 m**.
These constants are at the top of `waypoint.py`. It has no obstacle avoidance,
geofence, or per-waypoint dwell; obstacle clearance belongs to path generation.
Basic CSV/telemetry validation and stopping/landing remain part of execution.

Use a Python environment with Tkinter and `cflib` installed
(`python -m pip install -r crazyflie/requirements.txt`). The existing
`$HOME/Desktop/CrazyFlie/venv/bin/python` already has both dependencies; only the
flight scripts and CSV destination have moved into this project. From the
project directory, preview without connecting:

```bash
cd "$HOME/Desktop/ResNet_NRRT_GUI"
"$HOME/Desktop/CrazyFlie/venv/bin/python" crazyflie/waypoint.py --dry-run
```

The follower also supports `cflib 0.1.27` in `pngenv`: it uses the older
`platform` arming API when the newer `supervisor` interface is unavailable.

Omit `--dry-run` for a command-line flight, or launch the estimated-state window:

```bash
"$HOME/Desktop/CrazyFlie/venv/bin/python" crazyflie/state_gui.py
```

Click **Connect** to read estimated X/Y/Z in meters and roll/pitch/yaw in
degrees. Connecting does not arm or take off, and it works without a CSV.
Choose an exported CSV and click **Follow CSV** to take off and follow it.
The same radio connection supplies telemetry and flight commands. After start
alignment, the window also shows estimated map X/Y in pixels and map heading
in degrees. Missing/stale estimates show dashes. **Stop & land** stops following,
lands, and disconnects. Closing the window waits for flight cleanup. Both
scripts also accept an explicit CSV filename as their first argument.

After takeoff resets the estimator, the follower captures its initial hover
position and yaw once. Each target uses this fixed transform:

```text
estimator_target = hover_xy + R(initial_yaw - map_start_heading)
                             * meters_per_pixel * (map_x - start_x, -(map_y - start_y))
```

`R` is a counterclockwise 2D rotation. Subtracting the map start maps the first
waypoint to the current hover position. Flipping image Y matches Crazyflie's
right-handed coordinate convention; the controller then converts
estimator-frame error to body velocity using the current measured yaw.
See [Bitcraze's coordinate reference](https://www.bitcraze.io/documentation/system/platform/cf2-coordinate-system/)
and [MotionCommander reference](https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/api/cflib/positioning/motion_commander/).
In the CSV example, a drone starting at estimator `(0, 0)` with yaw zero targets
`(0, 0)`, `(0.5, 0)`, and `(0.5, -0.5)` meters. It starts at the map's `(15, 20)`
without first flying toward that coordinate as an offset.

Existing CLI `plan.py` exports containing only `x,y` are supported with
`--meters-per-pixel 0.01`; their first row supplies the map start and their map
heading defaults to zero. `--start-heading-deg` overrides the map launch heading
for either CSV format. Missing, empty, malformed, inconsistent, and nonfinite
CSV data fail before flight. The unrelated
`heatmap_probabilities.csv` contains network probabilities and is not a route.

Click **Import JSON map…** in **Map and endpoints** to generate a map from a
local JSON file. A complete example is provided in [`examples/map_import.json`](examples/map_import.json):

```json
{
  "width": 224,
  "height": 224,
  "start": [15, 15],
  "goal": [208, 208],
  "clearance": 0,
  "obstacles": [
    {"shape": "rectangle", "x": 70, "y": 70, "length": 55, "width": 25},
    {"shape": "circle", "x": 150, "y": 140, "radius": 20}
  ]
}
```

Rectangle x/y is the top-left pixel; `length` is its x extent and `width` its y
extent. Alternatively use rectangle `width`/`height` for x/y extents. Circle x/y
is its center and `radius` is in pixels. Field names and shape names are
case-insensitive, so `Shape`, `X`, `Y`, and `Rectangle` are accepted too.
You can use `size` as a circle radius or rectangle length (with a separate
`width`), or use a nested `size` object containing the shape's dimensions, such
as `"size": {"width": 55, "height": 25}` or `"size": {"radius": 20}`.

A bare array of obstacle objects, or an object containing only `obstacles`, uses
the GUI's current map dimensions, endpoints, and clearance. In a full object,
omitted map settings also keep their current values. Start/goal can be `[x, y]`
or `{"x": 15, "y": 15}`. Import replaces the current obstacle list, clears old
solver results, and immediately previews the new map; you can continue editing
it and click **Solve all**. Manual and imported maps have **no fixed obstacle-count
limit** and use the same integer dimensions, map bounds, and endpoint/clearance checks.
Malformed JSON or invalid geometry reports an error and leaves the current map
and results intact. Import is disabled while solvers run.

The solved map also displays the network's **per-pixel path-class probability**
underneath the paths. The fixed 0–1 color scale runs from purple (low) through teal
to yellow (high); obstacles and clearance margins keep their occupancy colors.
Use **Show neural probability heatmap** to hide/show it without rerunning a solver.
Enable **Eligible pixels only** to dim free pixels below the selected minimum
probability. The remaining colored pixels are the actual eligible neural targets;
obstacles and clearance margins retain their usual colors. This display option
does not alter planning.
The custom map's occupancy pixels and start/goal markers are fed into the network
at the map's original resolution, with the same padding and normalization as the
CLI. With refinement **Off**, **one inference per query** provides both the heatmap
and the NRRT* sampling corridor. Hiding the overlay only changes the display;
neural guidance remains active.

Set **Ellipsoid neural refinement → On** before clicking **Solve all** to enable
the informed mode. It starts with the existing neural-guided RRT* search. After
the first feasible solution, it constructs the 2D ellipse with start and goal as
its foci and the solution length as its major-axis length. Pixels outside the
ellipse become obstacles (`0`); original obstacles inside it are preserved. The
masked occupancy map, at its original dimensions and with the same endpoint
markers, is fed back into the loaded ResNet50/U-Net to predict a fresh corridor.
Both neural and uniform samples then come only from free pixels within the
ellipse and retain the original obstacle clearance. New edges are also restricted
to the ellipse. At rates below `1`, the current tree and feasible solution are
retained. At rate `1`, refreshed probabilities also prune branches and solutions
that fail the current pixel threshold.

**Ellipse refresh (iters)** controls how many search iterations run between
refresh checks after the first solution. It defaults to **5** and accepts positive
integers; **1** restores the previous per-improvement refresh timing. The first
solution still generates its ellipse and runs masked inference immediately.
For example, if that solution appears at iteration 100 and the interval is 5,
the next checks occur at 105, 110, 115, and so on. At a checkpoint, the planner
uses the shortest currently valid path and only regenerates the ellipse/reruns
the network if that path is shorter than the ellipse's existing length bound.
Unchanged checkpoints reuse the current mask and guidance.

Between checks, planning continues inside the most recently generated ellipse
using its cached neural guidance. The interval counts search iterations, including
rejected samples and skipped neural selections. Path improvements and convergence
timings are still recorded as they occur. A partial interval at the end of the
iteration budget or cancellation does not force an extra inference, so the final
path can be shorter than the displayed ellipse's length bound. The control is
disabled and has no effect when ellipsoid refinement is Off.

The GUI shows the original map with A* and RRT* results on the left, and the
masked map, magenta ellipse boundary, current red path, and refreshed probability
heatmap on the right. Update counts and cumulative refinement time appear in the
table. **Stop at first RRT* / NRRT* path** is disabled while refinement is On so the
search can continue. If no solution is found, no ellipse is generated. An empty
refined corridor causes neural selections to be skipped. Uniform selections,
when allowed by the sampling rate, still use free space **inside the ellipse**.
An already optimal straight path may collapse the ellipse to a line (or a point
for identical endpoints). **Off** is the default and uses NRRT* without ellipse
refreshes. Both modes use the probability threshold and source selection rules
below. Changing the setting clears previous
results; it applies to the next solve.

The GUI has independent controls for pixel eligibility and neural sampling rate:

| Control | Default | Meaning |
| --- | --- | --- |
| **Min neural probability** | `0.5` | A free pixel qualifies for neural sampling when its path-class probability is **greater than or equal to** this value. Range: 0–1. |
| **Auto min P: median of P > 10%** | Off | Set the minimum once per solve to the median of initial heatmap probabilities strictly above `0.10`. |
| **Neural sampling rate** | `0.5` | Probability of choosing a neural target selection on each search iteration. The remaining probability chooses uniform free-space sampling. GUI range: greater than 0 through 1. |

With automatic minimum enabled, the median uses all qualifying pixels in the first
heatmap, before free-space filtering. Values equal to `0.10` are excluded. For
example, qualifying probabilities `0.2, 0.4, 0.8, 0.9` produce a minimum of `0.6`.
This minimum stays fixed through ellipse updates and is calculated again for a
new solve. If no initial pixel exceeds `0.10`, the manual minimum is retained for
that entire solve. The comparison table and heatmap status show the effective
minimum; the manual input remains available as the fallback. Turning the checkbox
Off uses the manual minimum directly.

Neural targets are chosen uniformly from qualifying pixels, after clearance and
ellipse filtering. The planner uses the raw softmax probabilities for eligibility,
so thresholds below `0.5` work independently of the wrapper's binary class labels.
Changing the minimum does not change the neural/uniform source-selection rate.
At rate `1`, uniform targets are never drawn. If a neural selection has no eligible
pixel, that iteration is skipped instead of substituting a uniform target. The
table shows actual neural/uniform draws, eligible pixels, the probability cutoff,
and skipped neural selections. Draw counts plus skipped selections sum to the
iterations performed; source fractions fluctuate over a finite run.

At rates **below `1`**, the probability threshold controls neural **sample targets**.
RRT* steers toward each target, selects parents, rewires, and connects to the goal
using physical obstacle collision checks (and the ellipse boundary when active).
These straight edges can cross low-probability free pixels.

At rate **exactly `1`**, the planner additionally constrains the **entire path** to
pixels meeting the minimum probability. This includes the start and goal, every
steered edge, parent choice, rewire, and final goal connection. Supercover checks
include pixels touched along boundaries and at diagonal corners. Disconnected
qualifying regions cannot be bridged through lower-probability free pixels, and
even a direct start-to-goal connection must satisfy the threshold.

After each ellipse inference at rate `1`, the planner keeps only tree branches
connected to the root through currently qualifying pixels and rechecks goal
connections. An old path that fails the refreshed threshold is removed from the
display and final result. The informed cost bound continues to seek a qualifying
path at least as short as the earlier solution. If none is found, the result says
**No path after mask update**. The table shows the path-constraint mode and counts
of pruned vertices and invalidated paths. First-solution times and the chart
record paths observed during the run, which can include a subsequently invalidated
path; **Final path length** is shown only for a path valid under the current mask.

The earlier sampler used the wrapper's fixed class decision (approximately a
`0.5` cutoff) and substituted uniform samples whenever guidance was empty, even
at rate `1`. Probability-based eligibility, skipped empty neural selections, and
the explicit full-path constraint at rate `1` replace those behaviors.

The supplied checkpoint (`checkpoints/icra2024_resnet50_unet.pt`) loads on CPU
the first time you solve a map and is reused for later queries. Loading and
inference run in the background after A* and before NRRT*. Their elapsed time is
shown separately, along with search-only and setup-inclusive solve times. Cancelling during inference
takes effect after the current neural operation completes. If the checkpoint or
neural libraries are unavailable, NRRT* reports an error and the completed A* and
traditional RRT* results remain visible. It does not substitute plain RRT* for failed neural inference.
The checkpoint was trained on 224-by-224 random maps; prediction
quality on other sizes and layouts may vary.

The comparison table reports final path length in pixels, time to first solution,
total search time, and search iterations/visited cells. Both tree planners additionally report
the **time to last improvement**: elapsed search time when the final best path
length was first reached. The neural convergence plot records every strict best-length
improvement. These are observed finite-run metrics, not proof of mathematical
convergence. Search times use `time.perf_counter()` and exclude map construction,
planner construction, initial neural processing, final collision validation, and GUI drawing.
**Setup (planner / model)** covers seed initialization and tree construction for
traditional RRT*. For the neural planner it also includes device initialization,
initial model loading when needed, and inference. **First solution incl. setup**
and **Total time incl. setup** add each tree's own setup duration to its search
measurements. Each solver's time excludes the other comparison runs and map creation. A later
query reuses loaded weights and therefore has a lower setup cost. NRRT* search timing
includes convergence tracking and, when enabled, ellipse construction and repeated
neural inference. The separately reported refinement duration is already included
in search time; it is not added again to total time. A* timing includes its search bookkeeping. Host
scheduling can affect wall-clock results. The random seed controls NRRT* samples.

By default NRRT* searches for the full iteration budget to improve its path. Select
**Stop at first RRT* / NRRT* path** with refinement Off to stop each tree at its
own first feasible solution. An exhausted RRT* or
NRRT* budget is reported as “no path found,” rather than proving infeasibility. A*
exhaustion establishes that no path exists on this eight-neighbor raster graph.
A* optimizes grid-edge length, while RRT* and the neural planner can use continuous
straight edges, so their lengths need not match even after a long run. Unreachable or cancelled searches
display no path length instead of a misleading zero.

## Quick start on this computer

Your existing environment is `/home/smithbn4/miniconda3/envs/pngenv`. It already has the needed libraries. From a terminal:

```bash
cd "$HOME/Desktop/ResNet_NRRT_GUI"
conda activate /home/smithbn4/miniconda3/envs/pngenv
python plan.py --sample 0_0 --device cpu --stop-on-first
```

To run ellipsoid refinement from the CLI with the same implementation as the GUI:

```bash
python plan.py --sample 0_0 --device cpu --ellipsoid-refinement --refinement-interval 5 --iterations 3000
```

`--ellipsoid-refinement` requires a positive neural sample rate and cannot be
combined with `--stop-on-first`. The saved plot includes the final masked map and
ellipse; `result.json` includes the number and duration of refinement updates,
the configured `refinement_interval`, and the actual `refinement_iterations`.
The first solution triggers an immediate update; later checks occur every selected
number of iterations and only rerun inference for a shorter path.

If your terminal cannot find `conda`, you can directly use the existing interpreter:

```bash
/home/smithbn4/miniconda3/envs/pngenv/bin/python plan.py --sample 0_0 --device cpu --stop-on-first
```

Run these commands from this project's directory.

The planner saves a unique folder under `runs/planning/` with:

- `plan.png`: map, predicted guidance points, endpoints, and resulting path.
- `path.csv`: the path in x,y pixel coordinates.
- `result.json`: success, coordinates, path length, timing, parameters, and checkpoint path.

Without `--stop-on-first`, planning continues for the full iteration budget to improve the path. A no-solution result exits with status 2 and still saves its diagnostic image and JSON. An exhausted budget does not establish that no feasible path exists.

For a fresh environment, use Python 3.9:

```bash
conda env create -f environment.yml
conda activate resnet-nrrt
```

Or install `requirements.txt` into a Python 3.9 environment. The dependency versions preserve the original compatible Torch/Torchvision stack. This extraction does not need Open3D, SciPy, PointNet, ROS, or notebook packages. The supplied environment has no accessible CUDA device; CPU execution has been verified.

## Solve a provided map-------------------------------------------------------------------------

Use a PNG/JPEG or another OpenCV-readable image. By default, white pixels are free and black pixels are obstacles. Values greater than 127 are free; `--threshold` changes that rule. `--invert` reverses it. Input maps should represent occupancy, with obstacle geometry already encoded in their pixels.

```bash
python plan.py --map examples/map.png --start 132 112 --goal 29 12 \
  --clearance 3 --iterations 3000 --device cpu --stop-on-first
```

For your own file:

```bash
python plan.py --map /path/to/your_map.png --start 20 30 --goal 180 190 \
  --clearance 3 --iterations 5000
```

Replace the example endpoints with free pixels in your image. The origin is the **top-left**; x increases rightwards and y increases downwards. The image is indexed `[y, x]`. Endpoints are integer pixel coordinates. `--clearance` is a nonnegative integer radius in pixels, applied as square obstacle inflation and an equal margin at map boundaries. An invalid endpoint produces an error before inference.

Maps of other dimensions are padded with occupied pixels at their bottom/right to multiples of 32, then network outputs are cropped to the original dimensions. There is no resizing or change to endpoint/path coordinates. The supplied checkpoint was trained on 224-by-224 random worlds; guidance quality on very different maps or resolutions needs validation. Collision checking always uses the actual input occupancy map.

Other useful options:

```bash
python plan.py --sample 100_2 --split test --seed 100
python plan.py --sample 0_0 --neural-sample-rate 0.5 --step-len 10
python plan.py --sample 0_0 --neural-probability-threshold 0.8 --neural-sample-rate 1
python plan.py --sample 0_0 --dynamic-neural-threshold
python plan.py --sample 0_0 --checkpoint runs/my_training/best_unet.pt
python plan.py --map examples/map.png --start 132 112 --goal 29 12 --output runs/my_plan
python plan.py --help
```

The default device is `auto`: CUDA if available, otherwise CPU. A neural sample
rate of zero skips model loading and runs the underlying RRT* sampler, which can
be useful when checking a map. `--neural-probability-threshold` sets the inclusive
minimum pixel probability independently of `--neural-sample-rate`. At the default
rate `0.5`, each iteration has equal probability of selecting an eligible neural
target or a uniform free-space target. Empty neural selections are skipped, so
rate `1` always has zero uniform draws. The exported JSON records the threshold
and skipped-selection count as well as actual neural/uniform draws. Rate `1`
also enforces the pixel threshold along every path edge; exported fields include
`strict_neural_path`, `pruned_vertices`, and `invalidated_solutions`.
`--dynamic-neural-threshold` enables the same one-time initial median of `P > 0.10`
as the GUI checkbox and requires a positive neural sampling rate. Exported JSON
includes the effective minimum, `dynamic_neural_threshold`, `threshold_source`,
and `dynamic_threshold_candidate_count`.

## Included data and pretrained weights

```text
checkpoints/icra2024_resnet50_unet.pt    Original complete U-Net state dictionary
data/random_2d/train/                   1,000 maps; 4,000 labeled queries
data/random_2d/val/                     125 maps; 500 labeled queries
data/random_2d/test/                    125 maps; 500 labeled queries
```

Each split contains `envs.json`, `env_imgs/<map>.png`, and `astar_paths/<map>_<query>.txt`. The map configurations include endpoints and the original circles/rectangles. Planning uses the raster image for collision checks, so it also supports maps without analytic obstacle lists. Precomputed point-cloud NPZ files are unnecessary and were omitted.

The original three-channel input is preserved:

```text
start marker | goal marker | free-space map
```

Markers are 3-by-3 squares, clipped at image edges. Inputs use the original ImageNet mean/std normalization. The ResNet50 feature channels and decoder architecture are unchanged, including the two-class output. Therefore the original checkpoint loads strictly without renaming its tensor keys or downloading ImageNet weights. Changing input channels or decoder sizes would require new compatible weights.

## Generate new 2D training maps

The generator uses the original rectangle/circle map generator and eight-neighbor A* labeler, with an explicit configuration, seed, output location, and bounded retry count.

By default, **50% of the maps in each split** receive query-specific ellipsoidal
masks (rounded to a whole map count). The remaining maps use the original inputs.
For each masked query, the generator first solves the original map with A*, then
sets the ellipse cost bound to `A* path length + random slack`. The geometric
lower bound remains the **Euclidean start-to-goal distance**. Random slack defaults
to **1%–30% of the original A* length**, capped by the largest rotated ellipse that
fits completely within the map. A minimum minor radius of **2 pixels** avoids
nearly degenerate masks. Original obstacles are retained and pixels outside the
ellipse become obstacles.

The generator recomputes A* on the masked free space, preserving physical obstacle
clearance without inflating the artificial ellipse boundary. A query is retried if
no ellipse fits the border/slack/width constraints, the raster mask disconnects
the endpoints, or the new label path exceeds the simulated current-cost bound.
Retries are bounded, so incompatible settings report an error instead of running
indefinitely.

```bash
python generate_random_world_env_2d.py --output data/my_maps \
  --train-envs 1000 --val-envs 125 --test-envs 125 --seed 100
```

For a small first run:

```bash
python generate_random_world_env_2d.py --output data/small_maps \
  --train-envs 10 --val-envs 2 --test-envs 2 --samples-per-env 4
```

To configure the masked portion and slack range explicitly:

```bash
python generate_random_world_env_2d.py --output data/ellipse_maps \
  --train-envs 1000 --val-envs 125 --test-envs 125 \
  --ellipsoid-fraction 0.5 --ellipsoid-slack-min 0.01 --ellipsoid-slack-max 0.30 \
  --ellipsoid-min-minor-radius 2 --ellipsoid-query-attempts 50
```

Use `--ellipsoid-fraction 0` to generate only ordinary maps. The same settings
can be edited in `env_configs/random_2d.yml`. Slack settings are fractions of A*
path length, not pixel distances. The recorded ellipse metadata includes Euclidean
distance, original and masked A* lengths, sampled current cost, actual slack,
radii, orientation, center, and border cost limit.

Each masked environment keeps its original `env_imgs/<map>.png` for reference and
saves separate `env_imgs/<map>_<query>.png` occupancy images. `envs.json` links those
images through `query_images` and records per-query `ellipses`. This preserves the
requested number of queries while giving each start/goal pair its own ellipse.
All queries from one original map remain in the same dataset split. The training
and evaluation loaders automatically use the query images and clip dilated
positive labels to their free pixels. `plan.py --data-root ... --sample ...`
also recognizes these images and applies clearance only to physical obstacles.
Existing datasets without `query_images` continue to load as before.

Train on the generated mixture with:

```bash
python train_unet.py --data-root data/ellipse_maps --output runs/ellipse_training \
  --epochs 150 --batch-size 8 --device auto
```

Edit `env_configs/random_2d.yml` or pass `--config another_config.yml` to change map dimensions, obstacle sizes/counts, clearance, and endpoint separation. Keep one image resolution per generated dataset for batched training. Changing dimensions does not require multiples of 32 because the loader pads them. For rectangular maps, augmentation uses flips and 180-degree rotations so batch dimensions remain consistent.

Output directories must be new, protecting the included dataset. A* labels are raster paths. Their path thickness for network training is three pixels by default; they are reference grid paths, not exact continuous-space optima.

## Train or fine-tune the network

By default, training starts from the supplied ICRA checkpoint, freezes encoder parameters and BatchNorm state, and fine-tunes the decoder. The dataset loads maps/labels lazily rather than duplicating every image input in RAM.

```bash
python train_unet.py --data-root data/random_2d --output runs/my_training \
  --epochs 100 --batch-size 8 --device auto
```

Or train using the dataset you generated:

```bash
python train_unet.py --data-root data/my_maps --output runs/custom_training \
  --epochs 100 --batch-size 8 --learning-rate 0.001
```

Each run writes:

- `best_unet.pt`: model with the highest validation path IoU.
- `metrics.csv`: training/validation loss, path IoU, and epoch duration.
- `config.json`: parameters, class weights, and device.
- `loss_curve.png`: training and validation loss versus epoch, refreshed after every completed epoch.
- `final_accuracy_report.txt` and `final_accuracy_report.json`: final test results for the saved **best** checkpoint, evaluated after training finishes.

The CSV also records training and validation pixel accuracy. The final report includes weighted cross-entropy loss, pixel accuracy, mean per-query path IoU, global path IoU, path precision, recall, F1/Dice, sample/pixel counts and a confusion matrix. Accuracy metrics in JSON are fractions from 0 to 1; the text report displays percentages. Pixel accuracy includes all valid non-path pixels, including obstacles, so inspect path IoU and F1 as well. These are segmentation measurements against the A* corridor, not planning success rates or path-length error. Padding pixels are ignored.

The test split is evaluated only after training, using the checkpoint selected by validation path IoU. Use `--skip-test-evaluation` for datasets containing only train/val splits. `--max-test-samples N` limits this final evaluation for a quick pipeline check; the report always states how many queries were evaluated. A report on a limited subset is not a full test-set evaluation.

The graph and CSV remain available if you interrupt training with Ctrl+C. The automatic final report is produced only on normal completion. Checkpoint replacement is atomic, so an interrupted save leaves the previous complete `best_unet.pt` intact.

To generate reports for an existing or interrupted run, or regenerate its loss graph from `metrics.csv`:

```bash
python eval_unet.py --data-root data/random_2d \
  --checkpoint runs/my_training/best_unet.pt --split test \
  --output runs/my_training --device auto
```

`--output` on the evaluation command may be an existing directory. It writes the two final reports and, if `metrics.csv` is present there, refreshes `loss_curve.png`. Without `--output`, evaluation prints metrics to the terminal as before. A running Python process does not pick up these code changes; start a new training process to obtain the automatic graph and report.

`--output` must name a new directory, so training does not overwrite the included checkpoint or a previous run. `--train-encoder` also trains encoder weights and BatchNorm state. `--init-checkpoint /path/to/best_unet.pt` fine-tunes another compatible model. This initializes model weights rather than restoring an optimizer's previous state.

To initialize a new full network:

```bash
python train_unet.py --from-scratch --output runs/from_scratch --batch-size 8
```

To initialize its encoder from ImageNet, as in the original training setup:

```bash
python train_unet.py --from-scratch --imagenet --output runs/imagenet_training --batch-size 8
```

Only `--imagenet` may need an initial network download. Fully untrained runs train the encoder too; freezing random encoder weights is avoided. CPU training is supported but a full 100-epoch run will be slow. Reduce batch size if needed for memory; `--threads` sets CPU worker threads and `--workers` sets DataLoader processes.

Loss is class-weighted cross entropy for non-path/path pixels. Padding pixels are ignored. Validation selects the highest mean per-query path IoU. Partial final batches are handled using their actual sizes. This is segmentation evaluation, distinct from planner success or path length.

If a fully trained encoder sees a final singleton batch with a 1-by-1 bottleneck (a 32-by-32 input), that batch uses accumulated encoder BatchNorm statistics so no sample needs to be discarded.

Evaluate the supplied or a newly trained checkpoint:

```bash
python eval_unet.py --checkpoint checkpoints/icra2024_resnet50_unet.pt
python eval_unet.py --data-root data/my_maps --checkpoint runs/custom_training/best_unet.pt
python plan.py --sample 0_0 --checkpoint runs/my_training/best_unet.pt
```

For a brief pipeline check on an existing dataset, use `--epochs 1 --max-train-samples 3 --max-val-samples 3 --batch-size 2` with a new output directory. This checks execution, not training quality.

## Source layout

| Location | Responsibility |
| --- | --- |
| `plan.py` | Shared neural inference/NRRT* pipeline, custom-map/dataset CLI, output export |
| `gui.py` | Tkinter custom-map editor, NRRT*/A* comparison, guidance heatmap, timing and convergence |
| `path_planning_utils/custom_map.py` | Map dimensions, obstacle validation, and occupancy rasterization |
| `path_planning_utils/map_json.py` | JSON map loading, case-insensitive shape fields, and dimension validation |
| `path_planning_utils/heatmap.py` | Fixed-scale neural probability colors and legend |
| `generate_random_world_env_2d.py` | 2D map and A* label generation |
| `train_unet.py`, `eval_unet.py` | Training and segmentation evaluation |
| `unet/models/` | Original ResNet50 encoder and U-Net decoder |
| `unet/image_dataset.py`, `unet/training.py` | Lazy loading, labels, augmentation, loss and metrics |
| `wrapper/unet/unet_wrapper.py` | Same semantic preprocessing, padding, inference, coordinate conversion |
| `path_planning_classes/rrt_base_2d.py` | Tree storage, path cost and extraction |
| `path_planning_classes/rrt_star_2d.py` | Expansion, parent selection, rewiring, valid goal connection |
| `path_planning_classes/nrrt_star_gng_2d.py` | Mix neural guidance with free-space samples |
| `path_planning_classes/nirrt_star_gng_2d.py` | Optional informed ellipse and neural guidance refresh after path improvements |
| `path_planning_utils/informed.py` | Ellipse geometry, masked occupancy, and continuous boundary collision checks |
| `datasets/grid_map.py` | Occupancy maps, clearance inflation, supercover segment collision checks |
| `path_planning_utils/Astar_with_clearance.py` | Grid A* labeler and GUI solver, timing and cancellation |
| `tests/test_core.py` | Collision, empty-guidance handling, preprocessing, padding, and metric checks |
| `tests/test_gui_planning.py` | Custom-map validation, solver comparison, timing, and cancellation checks |
| `tests/test_gui_comparison.py` | Independent traditional RRT* baseline, matched search settings, and cancellation |
| `tests/test_gui_heatmap.py` | Shared NRRT* pipeline, neural sampling, matching heatmap, clearance, and failure checks |
| `tests/test_informed.py` | Ellipse masking, repeated inference, restricted samples/edges, cancellation, and Off compatibility |
| `tests/test_neural_sampling.py` | Inclusive probability threshold, source selection, skipped empty selections, and target/edge behavior |
| `tests/test_refinement_interval.py` | Refresh checkpoints, batched improvements, unchanged-path reuse, cancellation, and strict-path pruning |
| `tests/test_generator_ellipsoids.py` | Contained training ellipses, feasible A* labels, seeded generation, per-query image loading, and planning compatibility |
| `tests/test_map_json.py` | JSON geometry, schema errors, and GUI import/state-preservation checks |

Run the behavioral checks with:

```bash
python -m unittest discover -s tests -v
```

Before copying this project to your Desktop, validation on the existing CPU environment passed nine behavioral checks, loaded the supplied checkpoint strictly, solved a supplied test query and a 67-by-45 custom map, generated a new labeled dataset, completed one fine-tuning epoch and one from-scratch epoch, and reloaded/evaluated the saved fine-tuned checkpoint. Both short training runs used a partial final batch. These runs verify the pipeline, not convergence or performance on new maps.

The RRT* tree is allocated for one iteration budget. A fresh planner is constructed per query. Neural positives violating obstacle clearance are removed, and every accepted edge and the final exported path are collision-checked. Thin obstacles and diagonal corner crossings use a supercover raster traversal. No supplied analytic rectangle/circle geometry is required for custom-map planning.

## Provenance and scope of changes

The original repository's MIT license is retained in `LICENSE` (copyright Zhe Huang, 2024). The pretrained checkpoint and copied image/A* datasets come from your extracted ICRA 2024 downloads. `ASSETS.json` records the copied checkpoint's checksum and dataset counts.

The model architecture and semantic input format are preserved. Both modes use the configurable pixel-probability cutoff and neural/uniform source-selection rate; rate 1 adds the full-path probability constraint. The optional ellipsoid refinement mode reuses that network and tree, batching improved paths at configurable iteration checkpoints before masked inference. The RRT* code was reduced to the expansion machinery needed by NRRT*, and map collision checking was adapted to occupancy pixels to support arbitrary provided maps. This intentionally changes collision discretization from the original analytic circle/rectangle checker; this extraction is not a bit-for-bit reproduction of the paper's planning results.

Additional adaptations include command-line configuration, CPU support, offline checkpoint initialization, padding/cropping, lazy loading, bounded generation retries, safe output locations, valid goal-parent selection, configurable probability eligibility, explicit neural/uniform source selection, and optional grid-based ellipsoid refinement. Unused 3D, PointNet/PointNet++, original informed/Neural Connect branches, block/gap evaluation, historical results, archives, and extracted checkpoint internals are excluded. Your original `nirrt_star` folder was not modified by this extraction.
