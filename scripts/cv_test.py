import time

import numpy as np
from spatialmath import SE2, Twist2

from tangrams.server import Server

from tangrams.wheel_controller import velocity_to_wheel_powers
from tangrams.cv import ApriltagDetector, Camera, camera_pose3d_to_ground_pose2d, wait_for_ground_apriltag

APRILTAG_ID = 0
ROBOT_ID = 'smalltriangle1'

CONTROL_HZ = 20

ROTATION_REL_SPEED = 0.1

TRANSLATION_TOL = 3
ROTATION_TOL = np.pi/8

T_WDest = SE2(12, 12, np.pi/2)

def compute_move_direction(camera, apriltag_detector, T3d_WC):
    DEFAULT_DIRECTION = (np.array((0, 0)), 0)
    
    img = camera.capture_img()
    if img is None: return DEFAULT_DIRECTION

    # if self.imshow_window is not None:
    #     cv2.imshow(self.imshow_window, cv2.resize(img, None, fx=0.25, fy=0.25))

    detections = apriltag_detector.detect(img)

    T_WR = None

    for detection in detections:
        if detection.tag_id != APRILTAG_ID: continue

        T3d_CR = apriltag_detector.get_detection_pose(detection)
        T_WR = camera_pose3d_to_ground_pose2d(T3d_WC, T3d_CR)

    if T_WR is None:
        return DEFAULT_DIRECTION

    print("Position:", T_WR.t)
    t_RDest_W = T_WDest.t - T_WR.t

    if np.linalg.norm(t_RDest_W) < TRANSLATION_TOL:
        t_move_W = np.array((0, 0))
    else:
        t_move_W = t_RDest_W / np.linalg.norm(t_RDest_W)

    print("Direction Relative to the Ground:", t_move_W)
    t_move_R = T_WR.R.T @ t_move_W
    print("Direction Relative to the Robot:", t_move_R)

    theta_RDest = T_WDest.theta() - T_WR.theta()
    theta_RDest = (theta_RDest + np.pi) % (2*np.pi) - np.pi # wrap angle to [-pi, pi)

    if np.linalg.norm(theta_RDest) < ROTATION_TOL:
        theta_move = 0
    else:
        theta_move = np.sign(theta_RDest)

    # theta_move = 0

    return t_move_R, theta_move

def main():

    with Server() as server:
        camera = Camera()
        apriltag_detector = ApriltagDetector()

        print("Waiting for ground apriltag...")
        T3d_WC = wait_for_ground_apriltag(camera, apriltag_detector, ground_tag_id=APRILTAG_ID)
        print("T3d_WC:", T3d_WC)

        done = False

        while not done:
            start_timestamp = time.monotonic()

            t_move_R, theta_move = compute_move_direction(camera, apriltag_detector, T3d_WC)

            v_WRo_R = t_move_R
            w_WR = theta_move * ROTATION_REL_SPEED
            V_WR_R = Twist2(v_WRo_R, w_WR)

            wheel_powers = velocity_to_wheel_powers(V_WR_R)
            server.robots.send_action(ROBOT_ID, wheel_powers)

            elapsed_time = time.monotonic() - start_timestamp
            time.sleep(max(0, 1/CONTROL_HZ - elapsed_time))

if __name__ == "__main__":
    main()