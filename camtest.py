import cv2, time

for i in range(4):
    cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
    f = None
    for _ in range(30):
        ok, f = cap.read()
        time.sleep(0.03)
    print(i, "opened:", cap.isOpened(), "got frame:", ok, "brightness:", None if f is None else round(float(f.mean()), 1))
    cap.release()