"""Small estimated-pose window sharing the waypoint follower's connection."""
import argparse
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if __package__:
    from .waypoint import DEFAULT_CSV, PositionMonitor, connect, fly
    from .waypoint_csv import load_waypoints
else:
    from waypoint import DEFAULT_CSV, PositionMonitor, connect, fly
    from waypoint_csv import load_waypoints


class StateApp:
    def __init__(self, root, filename=DEFAULT_CSV):
        self.root = root
        root.title('Crazyflie — estimated state')
        root.resizable(False, False)
        self.monitor = PositionMonitor()
        self.stop_event, self.start_event = Event(), Event()
        self.connected, self.flying = Event(), Event()
        self.thread = self.plan = None
        self.closing = False
        self.filename = tk.StringVar(value=str(filename))
        self.status = tk.StringVar(value='Disconnected')
        self.values = {key: tk.StringVar(value='—') for key in (
            'x', 'y', 'z', 'roll', 'pitch', 'yaw', 'map_x', 'map_y', 'map_heading')}

        frame = ttk.Frame(root, padding=12)
        frame.pack()
        ttk.Label(frame, text='Waypoint CSV').grid(row=0, column=0, sticky='w')
        self.csv_entry = ttk.Entry(frame, textvariable=self.filename, width=55)
        self.csv_entry.grid(row=0, column=1, columnspan=4, padx=6)
        self.browse_button = ttk.Button(frame, text='Browse…', command=self.browse)
        self.browse_button.grid(row=0, column=5)
        fields = [('x', 'X (m)'), ('y', 'Y (m)'), ('z', 'Z (m)'),
                  ('roll', 'Roll (°)'), ('pitch', 'Pitch (°)'), ('yaw', 'Yaw (°)'),
                  ('map_x', 'Map X (px)'), ('map_y', 'Map Y (px)'), ('map_heading', 'Map heading (°)')]
        for index, (key, label) in enumerate(fields):
            row, column = 1+index//3, 2*(index % 3)
            ttk.Label(frame, text=label).grid(row=row, column=column, sticky='w', pady=8)
            ttk.Label(frame, textvariable=self.values[key], width=10).grid(row=row, column=column+1)
        ttk.Label(frame, text='Map pose appears after the flight start is aligned.').grid(
            row=4, column=0, columnspan=6, sticky='w')
        self.connect_button = ttk.Button(frame, text='Connect', command=self.connect)
        self.connect_button.grid(row=5, column=0, columnspan=2, pady=10)
        self.follow_button = ttk.Button(frame, text='Follow CSV', command=self.follow, state='disabled')
        self.follow_button.grid(row=5, column=2, columnspan=2)
        self.stop_button = ttk.Button(frame, text='Stop & land', command=self.stop_event.set, state='disabled')
        self.stop_button.grid(row=5, column=4, columnspan=2)
        ttk.Label(frame, textvariable=self.status, wraplength=600).grid(
            row=6, column=0, columnspan=6, sticky='w')
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh()

    def browse(self):
        filename = filedialog.askopenfilename(parent=self.root, initialdir=str(DEFAULT_CSV.parent),
                                              filetypes=[('Waypoint CSV', '*.csv')])
        if filename:
            self.filename.set(filename)

    def connect(self):
        if self.thread is not None and self.thread.is_alive():
            return
        self.monitor = PositionMonitor()
        self.stop_event.clear()
        self.start_event.clear()
        self.thread = Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        # This thread only handles the radio and controller. Tk stays on main.
        try:
            with connect(self.monitor) as scf:
                self.connected.set()
                while not self.stop_event.wait(0.1):
                    if self.start_event.is_set():
                        self.start_event.clear()
                        try:
                            fly(scf, self.plan, self.monitor, self.stop_event)
                        finally:
                            self.flying.clear()
            self.monitor.set_status('Disconnected')
        except Exception as error:
            self.monitor.set_status('Error: {}'.format(error))
        finally:
            self.connected.clear()
            self.flying.clear()

    def follow(self):
        if not self.connected.is_set() or self.flying.is_set() or self.stop_event.is_set():
            return
        try:
            self.plan = load_waypoints(self.filename.get())
            self.plan.estimator_waypoints()
        except (OSError, ValueError) as error:
            messagebox.showerror('Waypoint CSV', str(error), parent=self.root)
            return
        self.flying.set()
        self.start_event.set()

    def refresh(self):
        _, alignment, status = self.monitor.snapshot()
        for variable in self.values.values():
            variable.set('—')
        try:
            pose = self.monitor.get_pose()
            for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
                self.values[key].set('{:.3f}'.format(getattr(pose, key)))
            if alignment is not None:
                plan, home, initial_yaw = alignment
                mapped = plan.map_pose((pose.x, pose.y), pose.yaw, home, initial_yaw)
                for key, value in zip(('map_x', 'map_y', 'map_heading'), mapped):
                    self.values[key].set('{:.2f}'.format(value))
        except RuntimeError as error:
            if self.connected.is_set():
                status += ' — '+str(error)
        self.status.set(status)
        running = self.thread is not None and self.thread.is_alive()
        self.connect_button.configure(state='disabled' if running or self.closing else 'normal')
        can_follow = self.connected.is_set() and not self.flying.is_set() and not self.stop_event.is_set()
        self.follow_button.configure(state='normal' if can_follow and not self.closing else 'disabled')
        self.stop_button.configure(state='normal' if running else 'disabled')
        for widget in (self.csv_entry, self.browse_button):
            widget.configure(state='disabled' if self.flying.is_set() else 'normal')
        self.poll_id = self.root.after(100, self.refresh)

    def close(self):
        if not self.closing:
            self.closing = True
            self.stop_event.set()
            self._finish_close()

    def _finish_close(self):
        if self.thread is not None and self.thread.is_alive():
            self.root.after(100, self._finish_close)
        else:
            self.root.after_cancel(self.poll_id)
            self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', default=str(DEFAULT_CSV))
    args = parser.parse_args(argv)
    root = tk.Tk()
    StateApp(root, args.csv)
    root.mainloop()


if __name__ == '__main__':
    main()
