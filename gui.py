
import queue
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import plan as planning
from crazyflie.waypoint_csv import WaypointPlan, save_waypoints
from path_planning_classes.rrt_base_2d import RRTBase2D
from path_planning_classes.rrt_star_2d import RRTStar2D
from path_planning_utils.Astar_with_clearance import AStar
from path_planning_utils.custom_map import MapSpec, Obstacle, integer
from path_planning_utils.heatmap import probability_rgb
from path_planning_utils.map_json import load_map_json


WAYPOINT_PLANNERS = {'Neural (NRRT* / NIRRT*)': 'nrrt', 'RRT*': 'rrt', 'A*': 'astar'}


class MapCanvas(tk.Canvas):
    """Aspect-preserving occupancy view, using the actual solver mask."""
    def __init__(self, parent):
        super().__init__(parent, background='#e9eef3', highlightthickness=0,
                         width=330, height=360)
        self.grid_map = self.spec = None
        self.paths = []
        self.heatmap = None
        self.neural_mask = None
        self.photo = None
        self.bind('<Configure>', lambda event: self.redraw())

    def show(self, grid, spec, paths=(), heatmap=None, neural_mask=None):
        self.grid_map, self.spec, self.paths = grid, spec, paths
        if heatmap is not None and heatmap.shape != grid.binary_mask.shape:
            raise ValueError('Heatmap dimensions must match the occupancy map')
        self.heatmap = heatmap
        if neural_mask is not None and neural_mask.shape != grid.binary_mask.shape:
            raise ValueError('Neural eligibility dimensions must match the occupancy map')
        self.neural_mask = neural_mask
        self.redraw()

    def redraw(self):
        self.delete('all')
        if self.grid_map is None:
            self.create_text(20, 30, anchor='nw', text='Create a map to preview it.')
            return
        width, height = self.spec.width, self.spec.height
        scale = min(max(1, self.winfo_width()-56)/width,
                    max(1, self.winfo_height()-56)/height)
        pw, ph = max(1, int(width*scale)), max(1, int(height*scale))
        ox, oy = (self.winfo_width()-pw)/2, (self.winfo_height()-ph)/2
        # Nearest-neighbor display only; planning always uses full resolution.
        xs = np.minimum((np.arange(pw)*width/pw).astype(int), width-1)
        ys = np.minimum((np.arange(ph)*height/ph).astype(int), height-1)
        free = self.grid_map.binary_mask[np.ix_(ys, xs)] != 0
        valid = self.grid_map.valid_mask[np.ix_(ys, xs)]
        rgb = np.full((ph, pw, 3), 255, dtype=np.uint8)
        if self.heatmap is not None:
            rgb = probability_rgb(self.heatmap[np.ix_(ys, xs)])
        if self.neural_mask is not None:
            eligible = self.neural_mask[np.ix_(ys, xs)]
            rgb[~eligible] = (237, 240, 244)
            if self.heatmap is None:
                rgb[eligible] = (141, 217, 198)
        rgb[~valid] = (218, 224, 231)
        rgb[~free] = (40, 48, 62)
        ppm = 'P6\n{} {}\n255\n'.format(pw, ph).encode()+rgb.tobytes()
        self.photo = tk.PhotoImage(data=ppm, format='PPM')
        self.create_image(ox, oy, image=self.photo, anchor='nw')
        self.create_rectangle(ox, oy, ox+pw, oy+ph, outline='#8796a6')

        def position(point):
            return ox+(point[0]+0.5)*pw/width, oy+(point[1]+0.5)*ph/height

        if hasattr(self.grid_map, 'boundary_points'):
            segment = []
            for point in self.grid_map.boundary_points(361):
                if -0.5 <= point[0] <= width-0.5 and -0.5 <= point[1] <= height-0.5:
                    segment.extend(position(point))
                else:
                    if len(segment) >= 4:
                        self.create_line(*segment, fill='#c032bb', width=2)
                    segment = []
            if len(segment) >= 4:
                self.create_line(*segment, fill='#c032bb', width=2)

        for path, color, dash in self.paths:
            if len(path) > 1:
                coordinates = [v for point in path for v in position(point)]
                self.create_line(*coordinates, fill=color, width=2.5, dash=dash)
        for point, color, label in [(self.spec.start, '#118458', 'S'),
                                    (self.spec.goal, '#a85f00', 'G')]:
            x, y = position(point)
            self.create_oval(x-5, y-5, x+5, y+5, fill=color, outline='white')
            self.create_text(x+8, y-8, text=label, fill=color, anchor='sw')
        self.create_text(ox, oy-12, text='(0, 0)', anchor='w', fill='#506070')
        self.create_text(ox+pw, oy+ph+13, text='({}, {})'.format(width-1, height-1),
                         anchor='e', fill='#506070')


class PlanningApp:
    def __init__(self, root):
        self.root = root
        root.title('Custom map planner — A*, RRT*, and neural NRRT* / NIRRT*')
        root.geometry('1320x960')
        root.minsize(1080, 840)
        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.busy = False
        self.grid = self.spec = None
        self.obstacles = []
        self.results = {}
        self.history = []
        self.heatmap = None
        self.neural_mask = None
        self.heatmap_seconds = None
        self.neural_error = None
        self.refinement_grid = None
        self.refinement_updates = 0
        self.refinement_seconds = 0.0
        self.pruned_vertices = 0
        self.invalidated_solutions = 0
        self.live_path = np.empty((0, 2))
        self.ellipsoid_refinement = tk.BooleanVar(value=False)
        self.dynamic_neural_threshold = tk.BooleanVar(value=False)
        self.effective_neural_threshold = None
        self._network = None  # Loaded once, reused by subsequent worker runs.
        self.inputs = {}
        self.editable = []
        self.status = tk.StringVar(value='Set map dimensions, endpoints, and obstacles.')
        self._build_ui()
        self._sync_search_controls()
        for name in ('width', 'height', 'sx', 'sy', 'gx', 'gy', 'clearance', 'neural_threshold'):
            self.inputs[name].trace_add('write', lambda *args: self._invalidate())
        self.preview()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(80, self._poll)

    def _entry(self, parent, label, name, default, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=5, pady=3)
        variable = tk.StringVar(value=str(default))
        entry = ttk.Entry(parent, textvariable=variable, width=16)
        entry.grid(row=row, column=1, sticky='ew', padx=5, pady=3)
        self.inputs[name] = variable
        self.editable.append(entry)
        return entry

    def _button(self, parent, text, command):
        button = ttk.Button(parent, text=text, command=command)
        self.editable.append(button)
        return button

    def _build_ui(self):
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        # Scrollable form keeps every control reachable on smaller displays.
        sidebar = ttk.Frame(self.root, padding=8)
        sidebar.grid(row=0, column=0, sticky='ns')
        sidebar.rowconfigure(0, weight=1)
        scroller = tk.Canvas(sidebar, width=325, highlightthickness=0)
        scroller.grid(row=0, column=0, sticky='ns')
        scroll = ttk.Scrollbar(sidebar, command=scroller.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        scroller.configure(yscrollcommand=scroll.set)
        controls = ttk.Frame(scroller)
        window = scroller.create_window(0, 0, window=controls, anchor='nw', width=325)
        controls.bind('<Configure>', lambda event: scroller.configure(scrollregion=scroller.bbox('all')))
        scroller.bind('<Configure>', lambda event: scroller.itemconfigure(window, width=event.width))

        map_box = ttk.LabelFrame(controls, text='Map and endpoints (pixels)', padding=5)
        map_box.pack(fill='x', pady=(0, 8))
        fields = [('Map width', 'width', 224), ('Map height', 'height', 224),
                  ('Start x', 'sx', 15), ('Start y', 'sy', 15),
                  ('Goal x', 'gx', 208), ('Goal y', 'gy', 208),
                  ('Clearance radius', 'clearance', 0)]
        for row, (label, name, value) in enumerate(fields):
            self._entry(map_box, label, name, value, row)
        ttk.Label(map_box, text='Origin: top-left. x → right, y → down.\nInteger coordinates; width/height ≥ 2.',
                  justify='left').grid(row=len(fields), column=0, columnspan=2, sticky='w', padx=5, pady=5)
        self._button(map_box, 'Import JSON map…', self.import_json).grid(
            row=len(fields)+1, column=0, columnspan=2, sticky='ew', padx=5, pady=5)

        obstacle_box = ttk.LabelFrame(controls, text='Obstacles', padding=5)
        obstacle_box.pack(fill='x', pady=(0, 8))
        self.kind = tk.StringVar(value='Rectangle')
        self.kind_box = ttk.Combobox(obstacle_box, textvariable=self.kind,
                                    values=['Rectangle', 'Circle'], state='readonly', width=13)
        ttk.Label(obstacle_box, text='Shape').grid(row=0, column=0, sticky='w', padx=5)
        self.kind_box.grid(row=0, column=1, sticky='ew', padx=5)
        self.kind_box.bind('<<ComboboxSelected>>', self._shape_changed)
        self._entry(obstacle_box, 'x (left / center)', 'ox', 70, 1)
        self._entry(obstacle_box, 'y (top / center)', 'oy', 70, 2)
        self.size_label = ttk.Label(obstacle_box, text='Length along x')
        self.size_entry = self._entry(obstacle_box, '', 'size', 55, 3)
        self.size_label.grid(row=3, column=0, sticky='w', padx=5)
        self.obstacle_width_entry = self._entry(obstacle_box, 'Width along y', 'ow', 25, 4)
        self._button(obstacle_box, 'Add obstacle', self.add_obstacle).grid(row=5, column=0, columnspan=2, sticky='ew', pady=5)
        self.obstacle_list = tk.Listbox(obstacle_box, height=5, width=34, exportselection=False)
        self.obstacle_list.grid(row=6, column=0, columnspan=2, sticky='ew')
        obstacle_scroll = ttk.Scrollbar(obstacle_box, orient='vertical', command=self.obstacle_list.yview)
        obstacle_scroll.grid(row=6, column=2, sticky='ns')
        self.obstacle_list.configure(yscrollcommand=obstacle_scroll.set)
        self._button(obstacle_box, 'Remove selected', self.remove_obstacle).grid(row=7, column=0, pady=5)
        self._button(obstacle_box, 'Clear all', self.clear_obstacles).grid(row=7, column=1, pady=5)
        self.obstacle_count = ttk.Label(obstacle_box, text='0 obstacles')
        self.obstacle_count.grid(row=8, column=0, columnspan=2, sticky='w')

        solver_box = ttk.LabelFrame(controls, text='RRT* and neural search settings', padding=5)
        solver_box.pack(fill='x', pady=(0, 8))
        for row, (label, name, value) in enumerate([
                ('Iteration budget', 'iterations', 1500), ('Step length', 'step', 15),
                ('Random seed', 'seed', 100), ('Neural sampling rate', 'neural_rate', 0.5),
                ('Min neural probability', 'neural_threshold', 0.5)]):
            self._entry(solver_box, label, name, value, row)
        self.refinement_interval_entry = self._entry(
            solver_box, 'Ellipse refresh (iters)', 'refinement_interval', 5, 5)
        self.dynamic_threshold_check = ttk.Checkbutton(solver_box, text='Auto min P: median of P > 10%',
                                                       variable=self.dynamic_neural_threshold, command=self.preview)
        self.dynamic_threshold_check.grid(row=6, column=0, columnspan=2, sticky='w', pady=5)
        self.editable.append(self.dynamic_threshold_check)
        self.stop_first = tk.BooleanVar(value=False)
        self.stop_first_check = ttk.Checkbutton(solver_box, text='Stop at first RRT* / NRRT* path', variable=self.stop_first)
        self.stop_first_check.grid(row=7, column=0, columnspan=2, sticky='w', pady=5)
        self.editable.append(self.stop_first_check)
        ttk.Label(solver_box, text='Rate: chance of a neural target selection.\n'
                  'Min probability: pixels eligible for selection.\n'
                  'Empty neural selections are skipped.\n'
                  'Rate 1: every path edge must meet min P.\n'
                  'Lower rates allow edges through free space.',
                  justify='left').grid(row=8, column=0, columnspan=2, sticky='w', padx=5, pady=4)
        ttk.Label(solver_box, text='Ellipsoid neural refinement').grid(
            row=9, column=0, columnspan=2, sticky='w', padx=5, pady=(8, 3))
        switches = ttk.Frame(solver_box)
        switches.grid(row=10, column=0, columnspan=2, sticky='w', padx=5)
        for text, enabled in [('On', True), ('Off', False)]:
            switch = ttk.Radiobutton(switches, text=text, value=enabled,
                                     variable=self.ellipsoid_refinement, command=self._refinement_changed)
            switch.pack(side='left', padx=(0, 18))
            self.editable.append(switch)
        ttk.Label(solver_box, text='On: after the first path, mask to its ellipse,\n'
                  'rerun the network, and refine inside it.\n'
                  'Later refreshes wait the selected interval\n'
                  'and run only when a shorter path is found.\n'
                  'Off: use the original NRRT* search.', justify='left').grid(
            row=11, column=0, columnspan=2, sticky='w', padx=5, pady=5)
        buttons = ttk.Frame(controls)
        buttons.pack(fill='x')
        self._button(buttons, 'Preview map', self.preview).pack(side='left', expand=True, fill='x')
        self._button(buttons, 'Solve all', self.solve).pack(side='left', expand=True, fill='x', padx=3)
        self.cancel_button = ttk.Button(buttons, text='Cancel', command=self.cancel, state='disabled')
        self.cancel_button.pack(side='left')

        flight_box = ttk.LabelFrame(controls, text='Crazyflie waypoint CSV', padding=5)
        flight_box.pack(fill='x', pady=(8, 0))
        ttk.Label(flight_box, text='Path to export').grid(row=0, column=0, sticky='w', padx=5)
        self.waypoint_planner = tk.StringVar(value='Neural (NRRT* / NIRRT*)')
        self.waypoint_planner_box = ttk.Combobox(
            flight_box, textvariable=self.waypoint_planner, values=list(WAYPOINT_PLANNERS),
            state='readonly', width=22)
        self.waypoint_planner_box.grid(row=0, column=1, sticky='ew', padx=5, pady=3)
        self._entry(flight_box, 'Meters per pixel', 'meters_per_pixel', 0.01, 1)
        self._entry(flight_box, 'Start heading (deg)', 'start_heading_deg', 0, 2)
        ttk.Label(flight_box, text='1 cm per pixel = 0.01 m/pixel.\n'
                  'Initial nose direction on the map:\n'
                  '0 = right, 90 = up, 180 = left, -90 = down.', justify='left').grid(
            row=3, column=0, columnspan=2, sticky='w', padx=5, pady=5)
        self._button(flight_box, 'Export waypoint CSV…', self.export_waypoints).grid(
            row=4, column=0, columnspan=2, sticky='ew', padx=5, pady=5)

        main = ttk.Frame(self.root, padding=(4, 8, 12, 8))
        main.grid(row=0, column=1, sticky='nsew')
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        maps = ttk.Frame(main)
        maps.grid(row=0, column=0, sticky='nsew')
        maps.columnconfigure((0, 1), weight=1, uniform='map')
        maps.rowconfigure(0, weight=1)
        self.views = []
        for column, title in enumerate(['Original map — A* blue dashed / RRT* green', 'Neural map — NRRT* red']):
            box = ttk.LabelFrame(maps, text=title, padding=4)
            box.grid(row=0, column=column, sticky='nsew', padx=(0, 6))
            view = MapCanvas(box)
            view.pack(fill='both', expand=True)
            self.views.append(view)
        ttk.Label(main, text='Paths: A* blue dashed / RRT* green / Neural red\n'
                  'S: start   G: goal   Dark: obstacle / outside ellipse   Gray: clearance   Magenta: ellipse',
                  foreground='#506070').grid(row=1, column=0, sticky='w', pady=5)
        heatmap_box = ttk.Frame(main)
        heatmap_box.grid(row=2, column=0, sticky='ew', pady=(0, 5))
        self.show_heatmap = tk.BooleanVar(value=True)
        ttk.Checkbutton(heatmap_box, text='Show neural probability heatmap',
                        variable=self.show_heatmap, command=self._show_solution).pack(side='left')
        self.show_eligible = tk.BooleanVar(value=False)
        ttk.Checkbutton(heatmap_box, text='Eligible pixels only',
                        variable=self.show_eligible, command=self._show_solution).pack(side='left', padx=8)
        legend = tk.Canvas(heatmap_box, width=200, height=32, highlightthickness=0)
        legend.pack(side='left', padx=10)
        for index, color in enumerate(probability_rgb(np.linspace(0, 1, 160))):
            legend.create_line(20+index, 2, 20+index, 14,
                               fill='#{:02x}{:02x}{:02x}'.format(*color))
        for x, label in [(20, '0'), (100, '0.5'), (180, '1')]:
            legend.create_text(x, 24, text=label)
        self.heatmap_status = tk.StringVar(value='Neural path probability; appears after Solve all.')
        ttk.Label(main, textvariable=self.heatmap_status, wraplength=740,
                  foreground='#506070').grid(row=3, column=0, sticky='w', pady=(0, 5))
        self.metrics = ttk.Treeview(main, columns=('metric', 'astar', 'rrt', 'nrrt'), show='headings', height=17,
                                   selectmode='none')
        for name, title, width in [('metric', 'Measured metric', 220), ('astar', 'A* (8 neighbors)', 170),
                                   ('rrt', 'RRT* (traditional)', 185), ('nrrt', 'NRRT* (neural-guided)', 210)]:
            self.metrics.heading(name, text=title)
            self.metrics.column(name, width=width, minwidth=100)
        self.metrics.grid(row=4, column=0, sticky='ew')
        self._update_metrics()
        chart_box = ttk.LabelFrame(main, text='Neural planner — best observed path length over search time', padding=3)
        chart_box.grid(row=5, column=0, sticky='ew', pady=8)
        self.chart = tk.Canvas(chart_box, height=130, background='white', highlightthickness=0)
        self.chart.pack(fill='x')
        self.chart.bind('<Configure>', lambda event: self._draw_history())
        ttk.Label(main, text='Solution times and chart record paths observed during search; the displayed path must satisfy the current mask.\n'
                            'At rate 1, refreshed probabilities may invalidate earlier paths. Search includes ellipse updates.',
                  wraplength=740, foreground='#506070').grid(row=6, column=0, sticky='w')
        ttk.Label(self.root, textvariable=self.status, padding=8, wraplength=1050).grid(row=1, column=0, columnspan=2, sticky='ew')

    def _shape_changed(self, event=None):
        circle = self.kind.get() == 'Circle'
        self.size_label.configure(text='Radius' if circle else 'Length along x')
        self.obstacle_width_entry.configure(state='disabled' if circle or self.busy else 'normal')

    def _refinement_changed(self):
        if self.ellipsoid_refinement.get():
            self.stop_first.set(False)
        self._sync_search_controls()
        self.preview()

    def _sync_search_controls(self):
        # Refinement must continue past the first feasible path.
        self.stop_first_check.configure(
            state='disabled' if self.busy or self.ellipsoid_refinement.get() else 'normal')
        self.refinement_interval_entry.configure(
            state='disabled' if self.busy or not self.ellipsoid_refinement.get() else 'normal')

    def _number(self, name, label, minimum=0):
        return integer(self.inputs[name].get(), label, minimum)

    def _read_spec(self):
        spec = MapSpec(self._number('width', 'Map width', 2), self._number('height', 'Map height', 2),
                       (self._number('sx', 'Start x'), self._number('sy', 'Start y')),
                       (self._number('gx', 'Goal x'), self._number('gy', 'Goal y')),
                       tuple(self.obstacles), self._number('clearance', 'Clearance'))
        spec.validate()
        return spec

    def _error(self, error):
        messagebox.showerror('Check input', str(error) or type(error).__name__, parent=self.root)

    def _refresh_obstacles(self):
        self.obstacle_list.delete(0, 'end')
        for obstacle in self.obstacles:
            dimensions = 'r={}'.format(obstacle.size) if obstacle.kind == 'Circle' else '{} × {}'.format(obstacle.size, obstacle.width)
            self.obstacle_list.insert('end', '{} ({}, {}) {}'.format(obstacle.kind, obstacle.x, obstacle.y, dimensions))
        self.obstacle_count.configure(text='{} obstacles'.format(len(self.obstacles)))
        self._invalidate()

    def add_obstacle(self):
        try:
            obstacle = Obstacle(self.kind.get(), self._number('ox', 'Obstacle x'), self._number('oy', 'Obstacle y'),
                                self._number('size', 'Length / radius', 1),
                                self._number('ow', 'Rectangle width', 1) if self.kind.get() == 'Rectangle' else 1)
            obstacle.validate(self._number('width', 'Map width', 2), self._number('height', 'Map height', 2))
            self.obstacles.append(obstacle)
            self._refresh_obstacles()
        except ValueError as error:
            self._error(error)

    def remove_obstacle(self):
        selected = self.obstacle_list.curselection()
        if selected:
            del self.obstacles[selected[0]]
            self._refresh_obstacles()

    def clear_obstacles(self):
        self.obstacles.clear()
        self._refresh_obstacles()

    def import_json(self):
        if self.busy:
            return
        filename = filedialog.askopenfilename(parent=self.root, title='Import JSON map',
                                              filetypes=[('JSON maps', '*.json'), ('All files', '*')])
        if not filename:
            return
        try:
            defaults = dict(width=self.inputs['width'].get(), height=self.inputs['height'].get(),
                            start=[self.inputs['sx'].get(), self.inputs['sy'].get()],
                            goal=[self.inputs['gx'].get(), self.inputs['gy'].get()],
                            clearance=self.inputs['clearance'].get())
            spec = load_map_json(filename, defaults)
            grid = spec.build_grid()  # Validate occupancy/endpoints before applying any edits.
        except (OSError, ValueError, MemoryError) as error:
            self._error('Cannot import JSON map: {}'.format(error))
            return
        for name, number in dict(width=spec.width, height=spec.height,
                                 sx=spec.start[0], sy=spec.start[1],
                                 gx=spec.goal[0], gy=spec.goal[1], clearance=spec.clearance).items():
            self.inputs[name].set(str(number))
        self.obstacles = list(spec.obstacles)
        self._refresh_obstacles()
        self.spec, self.grid = spec, grid
        for view in self.views:
            view.show(grid, spec)
        self.status.set('Imported {}: {} × {} pixels, {} obstacles. Ready to solve.'.format(
            Path(filename).name, spec.width, spec.height, len(spec.obstacles)))

    def export_waypoints(self):
        if self.busy:
            return
        try:
            result = self.results.get(WAYPOINT_PLANNERS[self.waypoint_planner.get()])
            if self.spec is None or self.grid is None or result is None or not len(result['path']):
                raise ValueError('Solve the map and select a planner with a completed path before exporting')
            path = result['path']
            self._validate_path(self.grid, self.spec, path)
            plan = WaypointPlan(tuple(map(tuple, path)), self.spec.start,
                                self.inputs['meters_per_pixel'].get(),
                                self.inputs['start_heading_deg'].get())
            radius = max(np.hypot(x, y) for x, y in plan.estimator_waypoints())
            folder = Path(__file__).resolve().parent/'crazyflie'
            filename = filedialog.asksaveasfilename(
                parent=self.root, title='Export Crazyflie waypoint CSV',
                initialdir=str(folder),
                initialfile='map_waypoints.csv', defaultextension='.csv',
                filetypes=[('Waypoint CSV', '*.csv'), ('All files', '*')])
            if not filename:
                return
            save_waypoints(filename, plan)
            self.status.set('Exported {} waypoints from {} to {}. Scale: {:g} m/px; '
                            'start heading: {:g}°; furthest waypoint: {:.3f} m from start.'.format(
                                len(plan.points), self.waypoint_planner.get(), filename,
                                plan.meters_per_pixel, plan.start_heading_deg, radius))
        except (OSError, ValueError, RuntimeError) as error:
            self._error('Cannot export waypoints: {}'.format(error))

    def _invalidate(self):
        self.effective_neural_threshold = None
        self.grid = self.spec = None
        self.results.clear()
        self.history.clear()
        self.heatmap = None
        self.neural_mask = None
        self.heatmap_seconds = None
        self.neural_error = None
        self.refinement_grid = None
        self.refinement_updates = 0
        self.refinement_seconds = 0.0
        self.pruned_vertices = 0
        self.invalidated_solutions = 0
        self.live_path = np.empty((0, 2))
        self.heatmap_status.set('Neural path probability; appears after Solve all.')
        for view in self.views:
            view.show(None, None)
        self.views[0].master.configure(text='Original map — A* blue dashed / RRT* green')
        self.views[1].master.configure(text='Neural map — NRRT* red')
        self._update_metrics()
        self._draw_history()
        self.status.set('Map edited. Preview or solve to apply the current inputs.')

    def preview(self):
        if self.busy:
            return
        try:
            spec = self._read_spec()
            grid = spec.build_grid()
            self._invalidate()
            self.spec, self.grid = spec, grid
            for view in self.views:
                view.show(grid, spec)
            self.status.set('Preview: {} × {} pixels, {} obstacles. Ready to solve.'.format(spec.width, spec.height, len(spec.obstacles)))
        except (ValueError, MemoryError) as error:
            self._error(error)

    def _set_busy(self, busy):
        self.busy = busy
        for widget in self.editable:
            widget.configure(state='disabled' if busy else 'normal')
        self.kind_box.configure(state='disabled' if busy else 'readonly')
        self.waypoint_planner_box.configure(state='disabled' if busy else 'readonly')
        self.obstacle_list.configure(state='disabled' if busy else 'normal')
        self.cancel_button.configure(state='normal' if busy else 'disabled')
        self._shape_changed()
        self._sync_search_controls()

    def solve(self):
        if self.busy:
            return
        try:
            spec = self._read_spec()
            iterations = self._number('iterations', 'Iteration budget', 1)
            refinement_interval = (self._number('refinement_interval', 'Ellipse refresh interval', 1)
                                   if self.ellipsoid_refinement.get() else 5)
            seed = self._number('seed', 'Random seed')
            if seed > 2**32-1:
                raise ValueError('Random seed must be between 0 and 4294967295')
            step = float(self.inputs['step'].get())
            if not np.isfinite(step) or step <= 0:
                raise ValueError('Step length must be finite and positive')
            neural_rate = float(self.inputs['neural_rate'].get())
            if not 0 < neural_rate <= 1:
                raise ValueError('NRRT* neural sampling rate must be greater than 0 and at most 1')
            neural_threshold = float(self.inputs['neural_threshold'].get())
            if not 0 <= neural_threshold <= 1:
                raise ValueError('Minimum neural probability must be between 0 and 1')
        except ValueError as error:
            self._error(error)
            return
        self._invalidate()
        self.cancel_event.clear()
        self._set_busy(True)
        self.status.set('Building the full-resolution occupancy map…')
        threading.Thread(target=self._worker,
                         args=(spec, iterations, step, seed, self.stop_first.get(), neural_rate,
                               self.ellipsoid_refinement.get(), neural_threshold,
                               refinement_interval, self.dynamic_neural_threshold.get()), daemon=True).start()

    def _worker(self, spec, iterations, step, seed, stop_first, neural_rate,
                ellipsoid_refinement=False, neural_probability_threshold=0.5, refinement_interval=5,
                dynamic_neural_threshold=False):
        """Queue plain data; every Tk operation stays on the main thread."""
        try:
            grid = spec.build_grid()
            self.events.put(('map', (spec, grid)))
            if self.cancel_event.is_set():
                return
            self.events.put(('status', 'Solving A*…'))
            # All solvers start from the same original occupancy and clearance.
            astar = AStar(spec.start, spec.goal, grid.valid_mask, 0, 'euclidean')
            path, _ = astar.searching(cancel_check=self.cancel_event.is_set,
                                     progress_callback=lambda count: self.events.put(('status', 'Solving A*: {:,} cells visited…'.format(count))))
            path = np.asarray(path[::-1], dtype=float).reshape(-1, 2)
            self._validate_path(grid, spec, path)
            self.events.put(('result', ('astar', dict(path=path, seconds=astar.planning_seconds,
                             length=RRTBase2D.get_path_len(path), cancelled=astar.cancelled,
                             visited=len(astar.CLOSED)))))
            if self.cancel_event.is_set():
                return
            self.events.put(('status', 'Solving traditional RRT* with uniform free-space sampling…'))
            started = time.perf_counter()
            np.random.seed(seed)
            rrt = RRTStar2D(spec.start, spec.goal, step, iterations, grid)
            rrt_setup_seconds = time.perf_counter()-started
            planning.run_planner(rrt, stop_on_first=stop_first,
                cancel_check=self.cancel_event.is_set,
                progress_callback=lambda current: self.events.put(('status',
                    'RRT*: {:,} / {:,} iterations; {} path improvements recorded.'.format(
                        current.iterations_run, iterations, len(current.convergence_history)))))
            self.events.put(('result', ('rrt', self._tree_result(rrt, rrt_setup_seconds,
                             neural_samples=0, uniform_samples=rrt.iterations_run))))
            if self.cancel_event.is_set():
                return
            self.events.put(('status', 'Preparing NRRT*: loading model and predicting its sampling corridor…'))

            def refinement(current, stage):
                parent = current.search_goal_parent()
                self.events.put(('refinement', dict(stage=stage, grid=current.informed_env,
                                 scores=current.path_score if stage == 'guidance' else None,
                                 path=current.extract_path(parent) if parent is not None else np.empty((0, 2)),
                                 history=list(current.convergence_history),
                                 updates=current.refinement_updates, seconds=current.refinement_seconds,
                                 points=len(current.guidance), rate=current.neural_sample_rate,
                                 mask=current.neural_mask if stage == 'guidance' else None,
                                 threshold=current.neural_probability_threshold,
                                 threshold_source=current.threshold_source,
                                 interval=current.refinement_interval, iteration=current.iterations_run,
                                 pruned=current.pruned_vertices, invalidated=current.invalidated_solutions)))

            # Both entry points use plan.py's pipeline. Constructor inference
            # supplies both the planner's sampling corridor and the overlay.
            setup = planning.prepare_planner(grid, spec.start, spec.goal, step_len=step,
                                              iterations=iterations, seed=seed, device='cpu',
                                              neural_sample_rate=neural_rate, wrapper=self._network,
                                              ellipsoid_refinement=ellipsoid_refinement,
                                              refinement_callback=refinement,
                                              neural_probability_threshold=neural_probability_threshold,
                                              refinement_interval=refinement_interval,
                                              dynamic_neural_threshold=dynamic_neural_threshold)
            self._network = setup.wrapper
            planner = setup.planner
            self.events.put(('guidance', dict(scores=planner.path_score, seconds=setup.seconds,
                             points=len(planner.guidance), rate=planner.neural_sample_rate,
                             mask=planner.neural_mask, threshold=planner.neural_probability_threshold,
                             threshold_source=planner.threshold_source,
                             candidate_count=planner.dynamic_threshold_candidate_count)))
            if self.cancel_event.is_set():
                return
            self.events.put(('status', 'Solving NRRT*; waiting for its first path to start ellipsoid refinement…'
                             if ellipsoid_refinement else 'Solving NRRT* with neural-guided sampling…'))

            def progress(current):
                # Copy mutable history before handing it to the UI thread.
                self.events.put(('progress', (current.iterations_run, iterations, list(current.convergence_history))))

            planning.run_planner(planner, stop_on_first=stop_first, progress_callback=progress,
                                 cancel_check=self.cancel_event.is_set)
            self.events.put(('result', ('nrrt', self._tree_result(planner, setup.seconds,
                             guidance_points=len(planner.guidance), neural_rate=planner.neural_sample_rate,
                             neural_samples=planner.neural_samples, uniform_samples=planner.uniform_samples,
                             neural_probability_threshold=planner.neural_probability_threshold,
                             dynamic_neural_threshold=planner.dynamic_neural_threshold,
                             threshold_source=planner.threshold_source,
                             dynamic_threshold_candidate_count=planner.dynamic_threshold_candidate_count,
                             skipped_neural_samples=planner.skipped_neural_samples,
                             strict_neural_path=planner.neural_sample_rate == 1,
                             pruned_vertices=planner.pruned_vertices,
                             invalidated_solutions=planner.invalidated_solutions,
                             ellipsoid_refinement=ellipsoid_refinement,
                             refinement_updates=getattr(planner, 'refinement_updates', 0),
                             refinement_seconds=getattr(planner, 'refinement_seconds', 0.0),
                             refinement_interval=refinement_interval,
                             refinement_iterations=list(getattr(planner, 'refinement_iterations', []))))))
        except Exception as error:
            self.events.put(('error', '{}: {}'.format(type(error).__name__, error)))
        finally:
            self.events.put(('done', None))

    @staticmethod
    def _tree_result(planner, setup_seconds, **extra):
        result = dict(path=planner.path, seconds=planner.planning_seconds,
                      length=planner.get_path_len(planner.path), first=planner.first_solution_seconds,
                      best=planner.best_solution_seconds, cancelled=planner.cancelled,
                      iterations=planner.iterations_run, history=list(planner.convergence_history),
                      setup_seconds=setup_seconds, total_seconds=setup_seconds+planner.planning_seconds,
                      first_with_setup=(setup_seconds+planner.first_solution_seconds
                                        if planner.first_solution_seconds is not None else None))
        result.update(extra)
        return result

    @staticmethod
    def _validate_path(grid, spec, path):
        if len(path) and (not np.array_equal(path[0], spec.start) or
                          not np.array_equal(path[-1], spec.goal) or
                          any(grid.is_collision(a, b) for a, b in zip(path[:-1], path[1:]))):
            raise RuntimeError('Planner returned an invalid path')

    def _poll(self):
        try:
            while True:
                event, data = self.events.get_nowait()
                if event == 'map':
                    self.spec, self.grid = data
                    for view in self.views:
                        view.show(self.grid, self.spec)
                elif event == 'status':
                    self.status.set(data)
                elif event == 'guidance':
                    self.heatmap, self.heatmap_seconds = data['scores'], data['seconds']
                    self.effective_neural_threshold = data['threshold']

                    np.savetxt(
                        Path(__file__).resolve().parent / "heatmap_probabilities.csv",
                        self.heatmap,
                        delimiter = ",",
                        fmt = "%.8g",
                    )

                    self.neural_mask = data['mask']
                    if data['points']:
                        self.heatmap_status.set('NRRT* guidance: {:,} free pixels with P ≥ {:g}; {:.0%} neural / {:.0%} uniform selections. Model + guidance: {:.3f} s.'.format(
                            data['points'], data['threshold'], data['rate'], 1-data['rate'], self.heatmap_seconds))
                    else:
                        self.heatmap_status.set('No free pixels meet P ≥ {:g}. Neural selections are skipped; uniform selection rate: {:.0%}. Model + guidance: {:.3f} s.'.format(
                            data['threshold'], 1-data['rate'], self.heatmap_seconds))
                    if data['rate'] == 1:
                        self.heatmap_status.set(self.heatmap_status.get()+' Every path edge must also meet the probability threshold.')
                    if data['threshold_source'] == 'initial_median':
                        self.heatmap_status.set(self.heatmap_status.get()+
                            ' Auto minimum fixed for this solve: median of {:,} initial pixels with P > 10%.'.format(data['candidate_count']))
                    elif data['threshold_source'] == 'manual_fallback':
                        self.heatmap_status.set(self.heatmap_status.get()+
                            ' No initial pixels above 10%; manual minimum retained for this solve.')
                    self._update_metrics()
                    self._show_solution()
                elif event == 'refinement':
                    self.refinement_grid = data['grid']
                    self.refinement_updates, self.refinement_seconds = data['updates'], data['seconds']
                    self.pruned_vertices, self.invalidated_solutions = data['pruned'], data['invalidated']
                    self.live_path, self.history = data['path'], data['history']
                    self.heatmap = data['scores']
                    self.effective_neural_threshold = data['threshold']
                    self.neural_mask = data['mask']
                    if data['stage'] == 'mask':
                        self.status.set('NIRRT*: path found; masking the ellipse and rerunning neural inference…')
                        self.heatmap_status.set('Ellipse update {}: outside pixels are obstacles. Predicting a new corridor…'.format(data['updates']))
                    else:
                        sampling = ('{:,} eligible pixels; {:.0%} neural / {:.0%} uniform selections'.format(
                            data['points'], data['rate'], 1-data['rate']) if data['points'] else
                            'empty corridor; neural selections skipped; {:.0%} uniform selections'.format(1-data['rate']))
                        self.heatmap_status.set('NIRRT* ellipse update {} (best length {:.3f} px): {}. '
                            'Minimum P: {:g}. Refresh checks every {} iterations. Refinement: {:.3f} s.'.format(
                                data['updates'], self.refinement_grid.best_length, sampling, data['threshold'], data['interval'], data['seconds']))
                        if data['rate'] == 1:
                            self.heatmap_status.set(self.heatmap_status.get()+
                                ' All edges must meet minimum P; {} earlier solutions invalidated.'.format(data['invalidated']))
                        if data['threshold_source'] == 'initial_median':
                            self.heatmap_status.set(self.heatmap_status.get()+' Auto minimum remains fixed from the initial heatmap.')
                    self._update_metrics()
                    self._show_solution()
                    self._draw_history()
                elif event == 'progress':
                    count, total, self.history = data
                    mode = 'NIRRT* (inside ellipse)' if self.refinement_grid is not None else 'NRRT*'
                    self.status.set('{}: {:,} / {:,} iterations; {} path improvements recorded.'.format(mode, count, total, len(self.history)))
                    self._draw_history()
                elif event == 'result':
                    name, result = data
                    self.results[name] = result
                    if name == 'nrrt':
                        self.history = result['history']
                        if not len(result['path']) and result['invalidated_solutions']:
                            self.heatmap_status.set(self.heatmap_status.get()+
                                ' Earlier paths failed the refreshed probability constraint and were removed.')
                        elif len(result['path']) and not result['guidance_points']:
                            self.heatmap_status.set(self.heatmap_status.get()+
                                ' A feasible path is retained; the probability cutoff applies to sample targets.')
                    self._update_metrics()
                    self._show_solution()
                    self._draw_history()
                elif event == 'error':
                    self.neural_error = data
                    self.heatmap_status.set('NRRT* failed: '+data)
                    self._update_metrics()
                    self.status.set('Search failed: '+data)
                    self._error(data)
                elif event == 'done':
                    self._set_busy(False)
                    if self.cancel_event.is_set():
                        self.status.set('Cancelled. Completed results and currently valid paths are shown.')
                    elif len(self.results) == 3:
                        mode = 'NIRRT* with ellipsoid neural refinement' if self.ellipsoid_refinement.get() else 'NRRT*'
                        self.status.set('Finished: A*, traditional RRT*, and {} compared.'.format(mode))
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _show_solution(self):
        baseline_paths = [(self.results[key]['path'], color, dash) for key, color, dash in
                          [('astar', '#1768cc', (5, 3)), ('rrt', '#16854b', ())] if key in self.results]
        self.views[0].show(self.grid, self.spec, baseline_paths)
        path = self.results['nrrt']['path'] if 'nrrt' in self.results else self.live_path
        paths = [(path, '#d03b3b', ())] if len(path) else []
        if self.refinement_grid is not None:
            self.views[1].master.configure(text='NIRRT* — masked ellipse, refreshed heatmap, red path')
        self.views[1].show(self.refinement_grid if self.refinement_grid is not None else self.grid, self.spec, paths,
                           self.heatmap if self.show_heatmap.get() else None,
                           self.neural_mask if self.show_eligible.get() else None)

    def _update_metrics(self):
        for row in self.metrics.get_children():
            self.metrics.delete(row)
        astar, rrt, nrrt = (self.results.get(key) for key in ('astar', 'rrt', 'nrrt'))
        self.metrics.heading('nrrt', text='NIRRT* (ellipsoid)' if self.ellipsoid_refinement.get() else 'NRRT* (neural-guided)')

        def outcome(result, name):
            if result is None:
                if name == 'nrrt' and self.neural_error:
                    return 'Failed (see status)'
                return '—'
            if result['cancelled']:
                return 'Cancelled (path retained)' if len(result['path']) else 'Cancelled'
            if len(result['path']):
                return 'Path found'
            if name == 'nrrt' and result.get('invalidated_solutions'):
                return 'No path after mask update'
            return 'No grid path exists' if name == 'astar' else 'No path in budget'

        def seconds(result, key):
            value = result.get(key) if result else None
            return '—' if value is None else '{:.6f} s'.format(value)

        def length(result):
            return '{:.3f} px'.format(result['length']) if result and len(result['path']) else '—'

        astar_solution = seconds(astar, 'seconds') if astar and len(astar['path']) else '—'
        def sample_draws(result):
            return '{} / {}'.format(result['neural_samples'], result['uniform_samples']) if result else '—'

        rows = [('Status', outcome(astar, 'astar'), outcome(rrt, 'rrt'), outcome(nrrt, 'nrrt')),
                ('Final path length', length(astar), length(rrt), length(nrrt)),
                ('First solution (search)', astar_solution, seconds(rrt, 'first'), seconds(nrrt, 'first')),
                ('Last improvement (search)', '—', seconds(rrt, 'best'), seconds(nrrt, 'best')),
                ('Total search time', seconds(astar, 'seconds'), seconds(rrt, 'seconds'), seconds(nrrt, 'seconds')),
                ('Setup (planner / model)', '—', seconds(rrt, 'setup_seconds'), seconds(nrrt, 'setup_seconds')),
                ('First solution incl. setup', astar_solution, seconds(rrt, 'first_with_setup'), seconds(nrrt, 'first_with_setup')),
                ('Total time incl. setup', seconds(astar, 'seconds'), seconds(rrt, 'total_seconds'), seconds(nrrt, 'total_seconds')),
                ('Iterations / visited cells', str(astar['visited']) if astar else '—',
                 str(rrt['iterations']) if rrt else '—', str(nrrt['iterations']) if nrrt else '—'),
                ('Neural / uniform sample draws', '—', sample_draws(rrt), sample_draws(nrrt))]
        enabled = self.ellipsoid_refinement.get()
        updates = nrrt.get('refinement_updates', 0) if nrrt else self.refinement_updates
        refinement_seconds = nrrt.get('refinement_seconds', 0.0) if nrrt else self.refinement_seconds
        rows.extend([('Ellipsoid neural updates', '—', '—', str(updates) if enabled else 'Off'),
                     ('Refinement time (in search)', '—', '—', '{:.6f} s'.format(refinement_seconds) if enabled else '—'),
                     ('Min neural probability', '—', '—', '{:g}'.format(nrrt['neural_probability_threshold']) if nrrt else
                      '{:g}'.format(self.effective_neural_threshold) if self.effective_neural_threshold is not None else '—'),
                     ('Eligible neural pixels', '—', '—', str(nrrt['guidance_points']) if nrrt else
                      str(int(self.neural_mask.sum())) if self.neural_mask is not None else '—'),
                     ('Skipped neural selections', '—', '—', str(nrrt['skipped_neural_samples']) if nrrt else '—'),
                     ('Path probability constraint', '—', '—',
                      'Every edge' if nrrt and nrrt['strict_neural_path'] else 'Targets only' if nrrt else '—'),
                     ('Pruned vertices / paths', '—', '—',
                      '{} / {}'.format(nrrt['pruned_vertices'], nrrt['invalidated_solutions']) if nrrt else
                      '{} / {}'.format(self.pruned_vertices, self.invalidated_solutions))])
        for row in rows:
            self.metrics.insert('', 'end', values=row)

    def _draw_history(self):
        self.chart.delete('all')
        if not self.history:
            self.chart.create_text(20, 25, anchor='nw', text='NRRT* improvements will appear here after a path is found.', fill='#506070')
            return
        width, height = max(200, self.chart.winfo_width()), self.chart.winfo_height()
        left, top, right, bottom = 80, 15, width-20, height-33
        end = self.results.get('nrrt', {}).get('seconds', self.history[-1][1])
        end = max(end, 1e-6)
        lengths = [row[2] for row in self.history]
        low, high = min(lengths), max(lengths)
        margin = max((high-low)*0.12, high*0.01, 0.1)
        low, high = low-margin, high+margin

        def pos(seconds, length):
            return left+(right-left)*seconds/end, bottom-(bottom-top)*(length-low)/(high-low)

        self.chart.create_line(left, top, left, bottom, right, bottom, fill='#8796a6')
        points = []
        previous = self.history[0][2]
        for _, elapsed, length in self.history:
            points.extend(pos(elapsed, previous))
            points.extend(pos(elapsed, length))
            previous = length
        points.extend(pos(end, previous))
        self.chart.create_line(*points, fill='#d03b3b', width=2)
        x, y = pos(self.history[0][1], self.history[0][2])
        self.chart.create_oval(x-3, y-3, x+3, y+3, fill="#ce3939", outline='')
        for value in [min(lengths), max(lengths)]:
            _, y = pos(0, value)
            self.chart.create_text(left-7, y, text='{:.2f} px'.format(value), anchor='e')
        self.chart.create_text(left, bottom+14, text='0 s', anchor='w')
        self.chart.create_text(right, bottom+14, text='{:.4f} s'.format(end), anchor='e')

    def cancel(self):
        self.cancel_event.set()
        self.cancel_button.configure(state='disabled')
        self.status.set('Cancelling after the current planner operation…')

    def close(self):
        self.cancel_event.set()
        self.root.destroy()


def main():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise SystemExit('Cannot open Tkinter: {}. Run in a desktop session with Tk installed.'.format(error))
    PlanningApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
