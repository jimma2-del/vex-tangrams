import cv2

def list_working_cameras(max_to_test=10):
  available = []
  for i in range(max_to_test):
    print(i)
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
      ret, _ = cap.read()
      if ret:
        available.append(i)
      cap.release()
  return available


print("Working camera indices:", list_working_cameras())