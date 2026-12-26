import argparse
import time

import numpy as np
from spatialmath import SE2, Twist2

from tangrams.server import Server
from tangrams.visualization import Visualizer

from tangrams.wheel_controller import velocity_to_wheel_powers
from tangrams.cv import ApriltagDetector, Camera, camera_pose3d_to_ground_pose2d, wait_for_ground_apriltag

APRILTAG_ID = 0
ROBOT_ID = 'smalltriangle1'

CONTROL_HZ = 20

ROTATION_REL_SPEED = 0.1

TRANSLATION_TOL = 3
ROTATION_TOL = np.pi/8

T_WDest = SE2(12, 12, np.pi/2)

def detect_robot(camera, apriltag_detector, T3d_WC):
    img = camera.capture_img()
    if img is None: return None

    for detection in apriltag_detector.detect(img):
        if detection.tag_id != APRILTAG_ID: continue

        T3d_CR = apriltag_detector.get_detection_pose(detection)
        return camera_pose3d_to_ground_pose2d(T3d_WC, T3d_CR)

    return None

def compute_move_direction(T_WR, target=T_WDest):
    if T_WR is None:
        return np.zeros(2), 0

    print("Position:", T_WR.t)
    t_RDest_W = target.t - T_WR.t

    if np.linalg.norm(t_RDest_W) < TRANSLATION_TOL:
        t_move_W = np.array((0, 0))
    else:
        t_move_W = t_RDest_W / np.linalg.norm(t_RDest_W)

    print("Direction Relative to the Ground:", t_move_W)
    t_move_R = T_WR.R.T @ t_move_W
    print("Direction Relative to the Robot:", t_move_R)

    theta_RDest = target.theta() - T_WR.theta()
    theta_RDest = (theta_RDest + np.pi) % (2*np.pi) - np.pi # wrap angle to [-pi, pi)

    if np.linalg.norm(theta_RDest) < ROTATION_TOL:
        theta_move = 0
    else:
        theta_move = np.sign(theta_RDest)

    # theta_move = 0

    return t_move_R, theta_move

def compute_command(T_WR, target=T_WDest):
    translation, rotation = compute_move_direction(T_WR, target)
    return Twist2(translation, rotation * ROTATION_REL_SPEED)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=("2d", "3d", "off"), default="2d")
    args = parser.parse_args()

    with Server() as server:
        camera = Camera()
        apriltag_detector = ApriltagDetector()

        print("Waiting for ground apriltag...")
        T3d_WC = wait_for_ground_apriltag(camera, apriltag_detector, ground_tag_id=APRILTAG_ID)
        print("T3d_WC:", T3d_WC)

        viz = None
        if args.view != "off":
            viz = Visualizer(is_3d=args.view == "3d")
            viz.draw_camera(T3d_WC)

        while True:
            start_timestamp = time.monotonic()

            T_WR = detect_robot(camera, apriltag_detector, T3d_WC)
            V_WR_R = compute_command(T_WR)

            wheel_powers = velocity_to_wheel_powers(V_WR_R)
            server.robots.send_action(ROBOT_ID, wheel_powers)

            if viz is not None:
                viz.clear()

                viz.draw_pose(T_WDest, color="tab:green") # draw target

                if T_WR is not None: # draw robot and command
                    viz.draw_command(T_WR, V_WR_R)
                    viz.draw_pose(T_WR)

                if not viz.show():
                    viz = None

            elapsed_time = time.monotonic() - start_timestamp
            time.sleep(max(0, 1/CONTROL_HZ - elapsed_time))

if __name__ == "__main__":
    main()
