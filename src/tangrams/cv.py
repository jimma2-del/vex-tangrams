#!/usr/bin/env python3
"""
apriltag_canny.py

Usage examples:
  # webcam (index 0)
  python apriltag_canny.py --source 0 --tag-size 0.05

  # video file
  python apriltag_canny.py --source demo.mp4 --tag-size 0.05

  # single image
  python apriltag_canny.py --source some_image.jpg --tag-size 0.05

  # with camera intrinsics for pose estimation (fx fy cx cy)
  python apriltag_canny.py --source 0 --tag-size 0.05 --fx 600 --fy 600 --cx 320 --cy 240
"""

import numpy as np

import cv2
from pupil_apriltags import Detector

# T_AB: pose of B wrt A (in INCHES)
# R_AB: rotation of B wrt A
# p_AB: position of B wrt A

# Frames:
    # C: Camera
    # W: World (Ground, z-axis up)
    # R: Robot (z-axis up)

class Positionator:
    SOURCE = 1 # camera device
    TAG_SIZE = 3.93701 # in INCHES
    CAMERA_PARAMS = (2.40008860e+03, 2.37623537e+03, 1.66720526e+03, 9.69274400e+02) # fx, fy, cx, cy
    CAMERA_CAPTURE_PX = (3840, 2160)

    def __init__(self):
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
    
        self.R_WC = None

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

    def get_positions(self):
        img = self.get_img()

        if img is None:
            return

        detections = self.detect(img)

        cv2.imshow("AprilTag + Tangram Detector", cv2.resize(img, None, fx=0.25, fy=0.25))

        for detection in detections:
            if detection.tag_id != 0: continue

            R_CR = detection.pose_R
            p_CR = detection.pose_t[:, 0]

            if self.R_WC is None:
                self.R_WC = R_CR.T

                # 2d direction of camera +x on the ground
                p2d_camera_posX = (self.R_WC @ np.array((1, 0, 0)))[:2]
                p2d_camera_posX /= np.linalg.norm(p2d_camera_posX)

                self.R_WC = np.array((
                    (p2d_camera_posX[0], -p2d_camera_posX[1], 0),
                    (p2d_camera_posX[1], p2d_camera_posX[0], 0),
                    (0, 0, 0)
                )) @ self.R_WC

            return self.R_WC @ p_CR, self.R_WC @ R_CR

def main(
    SOURCE = 1, # camera device
    TAG_SIZE = 0.1, # in meters
    CAMERA_PARAMS = (2.40008860e+03, 2.37623537e+03, 1.66720526e+03, 9.69274400e+02), # fx, fy, cx, cy
    CAMERA_CAPTURE_PX = (3840, 2160), #(1280, 720)
):
    detector = Detector(
        families='tag36h11',
        nthreads=4,
        quad_decimate=1.5,
        quad_sigma=0.0,
        refine_edges=True,
        decode_sharpening=0.25,
        debug=0
    )

    cap = cv2.VideoCapture(SOURCE, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        print(f"Failed to open source: {SOURCE}")
        return

    # Set your target resolution (e.g., 1920x1080)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_CAPTURE_PX[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CAPTURE_PX[1])

    # Verify what the camera actually accepted
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Resolution set to: {width}x{height}")

    print("Press ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        darker = frame
        darker = cv2.convertScaleAbs(frame, alpha=2, beta=-100)
        gray = cv2.cvtColor(darker, cv2.COLOR_BGR2GRAY)

        detections = detector.detect(gray, estimate_tag_pose=True, camera_params=CAMERA_PARAMS, tag_size=TAG_SIZE)
        # detections = detector.detect(gray)

        for detection in detections:
            if detection.tag_id != 0: continue
            # print(f"Translation (X, Y, Z): {detection.pose_t[:, 0]}")
            # print(detection.pose_R.T @ detection.pose_t[:, 0])
            # print(detection.pose_R.T)

        # read current Canny / area parameters
        # cv2.imshow("AprilTag + Tangram Detector", gray)
        cv2.imshow("AprilTag + Tangram Detector", cv2.resize(gray, None, fx=0.25, fy=0.25))
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()