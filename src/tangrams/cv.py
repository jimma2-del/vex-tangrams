import time

import numpy as np

from spatialmath import SO3, SE3, SE2

import cv2
from pupil_apriltags import Detector

# all distance units are INCHES

# poses are 2d unless suffixed: T3d_...

# T_WA: pose of A wrt W
# R_WA: rotation of A wrt W
# t_AB_W: translation of B relative to A, expressed in frame W
    # t_AB is implicitly expressed in frame A

# Frames:
    # C: Camera
    # W: World (Ground, z-axis up)
    # R: Robot (z-axis up)
    # G: Ground; same as Robot but used for calibration poses

class Camera:

    def __init__(self, source=1, resolution=(3840, 2160)):
        self.source = source
        self.resolution = resolution

        self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera source: {self.source}")
    
        # set target resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
    
        # verify what the camera actually accepted
        width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"Camera Resolution set to: {width}x{height}")

    def capture_img(self):
        ret, frame = self.cap.read()
        
        if not ret:
            return

        return frame

class ApriltagDetector:
    ROBOT_IDS = [
        'smalltriangle1', 'smalltriangle2',
        'mediumtriangle',
        'largetriangle1', 'largetriangle2',
        'square',
        'parallelogram'
    ]

    def __init__(self,
        tag_size = 3.93701, # in INCHES
        camera_params = (2.40008860e+03, 2.37623537e+03, 1.66720526e+03, 9.69274400e+02) # fx, fy, cx, cy
    ):
        self.tag_size = tag_size
        self.camera_params = camera_params

        self.detector = Detector(
            families='tag36h11',
            nthreads=8,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=True,
            decode_sharpening=0.25,
            debug=0
        )
    
        self.T3d_WC = None

    def preprocess_img(self, img):
        img = cv2.convertScaleAbs(img, alpha=2, beta=-100) # darken
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # grayscale

        return img

    def detect_preprocessed(self, img):
        return self.detector.detect(img, 
            estimate_tag_pose=True, 
            camera_params=self.camera_params, 
            tag_size=self.tag_size
        )

    def detect(self, img):
        return self.detect_preprocessed(self.preprocess_img(img))

    def get_detection_pose(self, detection):
        return SE3.Rt(detection.pose_R, detection.pose_t[:, 0]) * SE3.Rx(np.pi)
            # must flip since apriltag axes convention is x, y, z = forward, right, down

    def get_robot_pose3ds(self, detections):
        poses = {}

        for detection in detections:
            if detection.tag_id >= len(self.ROBOT_IDS): continue

            poses[self.ROBOT_IDS[detection.tag_id]] = self.get_detection_pose(detection)

        return poses

def get_camera_pose_in_view_centric_world_frame(T3d_CG):
    """Given a ground pose (+z up) relative to the camera, creates a world frame such that
        its xy axes run parallel to the ground, +z is the same as the ground's +z;
        its x axis aligns with the camera's x axis (projected onto the ground);
        its origin is the center of the camera's view.

    Returns the camera's pose in this newly constructed world frame."""

    T3d_GC = T3d_CG.inv()
    R3d_GC = SO3(T3d_GC.R)

    # align world +x to camera +x (projected onto the ground)
    t_Cx_G = R3d_GC.R[:2, 0] # project camera +x onto the ground
    theta_GxCx = np.arctan2(t_Cx_G[1], t_Cx_G[0]) # get angle we need to rotate to align
    R3d_WC = SO3.Rz(-theta_GxCx) * R3d_GC # rotate R3d_GC about world Z axis to align

    # set world origin to the center of the camera's view (ie. intersection of camera +z w/ ground)
    t3d_Cz_W = R3d_WC.R[:, 2] # get camera +z in world frame
    ray_dist = -T3d_GC.t[2] / t3d_Cz_W[2] # intersect ray along camera +z with the ground
    t3d_CoWo_W = ray_dist * t3d_Cz_W # get intersection position -> this will become the world origin
    t3d_WoCo_W = -t3d_CoWo_W # reverse to get camera position relative to world origin

    return SE3.Rt(R3d_WC, t3d_WoCo_W)

def camera_pose3d_to_ground_pose2d(T3d_WC, T3d_CR):
    T3d_WR = T3d_WC * T3d_CR # z translation and non-z-axis rotations should be minimal
    
    # convert to 2d by igorning z translation and non-z-axis rotations (projects onto the ground)
    t_Rx_W = T3d_WR.R[:2, 0]
    theta_WR = np.arctan2(t_Rx_W[1], t_Rx_W[0])

    return SE2(T3d_WR.t[0], T3d_WR.t[1], theta_WR)

def wait_for_ground_apriltag(camera, apriltag_detector, ground_tag_id=7, rescan_delay=0.5):
    while True:
        img = camera.capture_img()

        if img is not None:
            detections = apriltag_detector.detect(img)

            for detection in detections:
                if detection.tag_id != ground_tag_id: continue

                T3d_CG = apriltag_detector.get_detection_pose(detection)
                return get_camera_pose_in_view_centric_world_frame(T3d_CG)

        time.sleep(rescan_delay)