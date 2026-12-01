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

def main(
    SOURCE = 1, # camera device
    TAG_SIZE = 0.149, # in meters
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