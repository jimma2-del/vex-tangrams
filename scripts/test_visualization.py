"""Preview manually specified robot poses and commands without hardware."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from spatialmath import SE2, SE3, Twist2

from tangrams.visualization import Visualizer

CAMERA = SE3(0, 0, 45) * SE3.Rx(np.pi - np.pi/4)
TARGET = SE2(12, 12, np.pi / 2)

ROBOTS = [
    (SE2(-18, 8, 0), Twist2([0.8, 0.6], 0.1)),
    (SE2(0, -12, np.pi / 2), Twist2([0, 1], -0.15)),
    (SE2(20, -8, np.pi), Twist2([0, 0], 0)),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=("2d", "3d"), default="2d")
    args = parser.parse_args()

    viz = Visualizer(is_3d=args.view == "3d")

    viz.draw_camera(CAMERA)

    viz.draw_pose(TARGET, color="tab:green")

    for pose, command in ROBOTS:
        viz.draw_command(pose, command)
        viz.draw_pose(pose)

    plt.show(block=True)

if __name__ == "__main__":
    main()
