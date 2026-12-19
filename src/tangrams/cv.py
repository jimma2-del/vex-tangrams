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

class ApriltagDetector:
    SOURCE = 1 # camera device
    TAG_SIZE = 3.93701 # in INCHES
    CAMERA_PARAMS = (2.40008860e+03, 2.37623537e+03, 1.66720526e+03, 9.69274400e+02) # fx, fy, cx, cy
    CAMERA_CAPTURE_PX = (3840, 2160)

    ROBOT_IDS = [
        'smalltriangle1', 'smalltriangle2',
        'mediumtriangle',
        'largetriangle1', 'largetriangle2',
        'square',
        'parallelogram'
    ]

    def __init__(self, imshow_window=True):
        self.imshow_window = imshow_window

        self.detector = Detector(
            families='tag36h11',
            nthreads=4,
            quad_decimate=1.5,
            quad_sigma=0.0,
            refine_edges=True,
            decode_sharpening=0.25,
            debug=0
        )

        self.cap = cv2.VideoCapture(self.SOURCE, cv2.CAP_DSHOW)
        if self.cap is None or not self.cap.isOpened():
            print(f"Failed to open source: {self.SOURCE}")
            return
    
        # Set your target resolution (e.g., 1920x1080)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.CAMERA_CAPTURE_PX[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.CAMERA_CAPTURE_PX[1])
    
        # Verify what the camera actually accepted
        width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"Resolution set to: {width}x{height}")
    
        self.T3d_WC = None


    def capture_img(self):
        ret, frame = self.cap.read()
        
        if not ret:
            return

        return frame

    def process_img(self, img):
        img = cv2.convertScaleAbs(img, alpha=2, beta=-100) # darken
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # grayscale

        return img

    def get_img(self):
        img = self.capture_img()

        if img is None:
            return
    
        return self.process_img(img)

    def detect(self, img):
        return self.detector.detect(img, 
            estimate_tag_pose=True, 
            camera_params=self.CAMERA_PARAMS, 
            tag_size=self.TAG_SIZE
        )

    def get_poses(self):
        img = self.get_img()

        if img is None:
            return

        detections = self.detect(img)

        if self.imshow_window is not None:
            cv2.imshow(self.imshow_window, cv2.resize(img, None, fx=0.25, fy=0.25))

        T_WRs = {}

        for detection in detections:
            if detection.tag_id < 0 or detection.tag_id >= len(self.ROBOT_IDS): continue
            robot_id = self.ROBOT_IDS[detection.tag_id]

            T3d_CR = SE3.Rt(detection.pose_R, detection.pose_t[:, 0])

            if self.T3d_WC is None:
                T3d_RC = T3d_CR.inv()
                R3d_RC = SO3(T3d_RC.R)

                # align world +x to camera +x (projected onto the ground)
                t_Cx_R = R3d_RC.R[:2, 0] # project camera +x onto the ground (robot frame)
                theta_RxCx = np.arctan2(t_Cx_R[1], t_Cx_R[0]) # get angle we need to rotate to align
                R3d_WC = SO3.Rz(-theta_RxCx) * R3d_RC # rotate R3d_RC about world Z axis to align

                # set world origin to the center of the camera's view (ie. intersection of camera +z w/ ground)
                t3d_Cz_W = R3d_WC.R[:, 2] # get camera +z in world frame
                ray_dist = -T3d_RC.t[2] / t3d_Cz_W[2] # intersect ray along camera +z with the ground
                t3d_CoWo_W = ray_dist * t3d_Cz_W # get intersection position -> this will become the world origin
                t3d_WoCo_W = -t3d_CoWo_W # reverse to get camera position relative to world origin

                self.T3d_WC = SE3.Rt(R3d_WC, t3d_WoCo_W)

            T_WRs[robot_id] = camera_pose3d_to_ground_pose2d(self.T3d_WC, T3d_CR)

        return T_WRs

def camera_pose3d_to_ground_pose2d(T3d_WC, T3d_CR):
    T3d_WR = T3d_WC * T3d_CR # z translation and non-z-axis rotations should be minimal
    
    # convert to 2d by igorning z translation and non-z-axis rotations (projects onto the ground)
    t_Rx_W = T3d_WR.R[:2, 0]
    theta_WR = np.arctan2(t_Rx_W[1], t_Rx_W[0])

    return SE2(T3d_WR.t[0], T3d_WR.t[1], theta_WR)