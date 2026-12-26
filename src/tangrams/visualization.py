"""Small Matplotlib debug view for ground-plane robot motion."""

import matplotlib.pyplot as plt
import numpy as np
from spatialmath import SE2, SE3, Twist2

class Visualizer:
    def __init__(self, is_3d=False, bounds=((-40, -30), (40, 30))):
        self.is_3d = is_3d

        self.fig = plt.figure(figsize=(9, 7), layout="tight")
        self.ax = self.fig.add_subplot(projection="3d" if is_3d else None)

        (xmin, ymin), (xmax, ymax) = bounds
        self.ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="X", ylabel="Y")

        self.ax.grid(True)

        if is_3d:
            self.ax.set_zlim(0, 60)
            self.ax.set_box_aspect((xmax - xmin, ymax - ymin, 60))
        else:
            self.ax.set_aspect("equal")

        plt.show(block=False)

    def draw_camera(self, pose3d: SE3):
        """Draw the fixed camera. The camera is kept between clears. Does nothing in 2d mode."""

        if not self.is_3d:
            return
        
        self.ax.set_zlim(0, max(10, pose3d.t[2] + 5))

        self.ax.set_box_aspect([ np.ptp(lim) for lim in 
            (self.ax.get_xlim(), self.ax.get_ylim(), self.ax.get_zlim())])

        pose3d.plot(ax=self.ax, axislabel=False, color=("r", "g", "b"), length=8)

        self.ax.text(*pose3d.t, "Camera", va="bottom")

    def _arrow(self, points, color):
        """Draw a straight or curved path with a head along its final segment."""

        dx, dy = points[-1] - points[-2]
        length = np.hypot(dx, dy)

        if length == 0:
            return
        
        head_size = min(1.5, np.linalg.norm(points[-1] - points[0]) / 2)

        back = np.array([dx, dy]) / length * head_size
        side = np.array([-back[1], back[0]]) * 0.5
        base = points[-1] - back

        path = np.vstack((points, base + side, points[-1], base - side))

        self.ax.plot(*path.T, color=color, linewidth=2)

    def draw_pose(self, pose: SE2, color="black"):
        self.ax.plot(*pose.t, "o", color=color, markersize=4) # posiiton
        self._arrow([pose.t, pose.t + 4 * pose.R[:, 0]], color) # rotation

    def draw_command(self, pose: SE2, command: Twist2, scale=8, rotation_scale=15):
        """Draw robot-relative translation and signed rotation."""

        self._arrow([pose.t, pose.t + scale * (pose.R @ command.v)], "tab:blue")

        if command.w: # draw rotation command as a curved arrow
            sweep = np.clip(rotation_scale * command.w, -1.5 * np.pi, 1.5 * np.pi)
            angles = pose.theta() + np.pi + np.linspace(-sweep / 2, sweep / 2, 32)
            arc = pose.t + 4 * np.column_stack((np.cos(angles), np.sin(angles)))

            self._arrow(arc, "tab:orange")

    def clear(self):
        """Clear ground drawings. The camera is kept between clears."""

        for line in list(self.ax.lines):
            line.remove()

    def show(self):
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

        return plt.fignum_exists(self.fig.number)
