import cv2, time

backends = {"ANY": cv2.CAP_ANY, "DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}
for name, be in backends.items():
    for i in range(3):
        cap = cv2.VideoCapture(i, be)
        ok, f = False, None
        for _ in range(30):
            ok, f = cap.read()
            time.sleep(0.03)
        print(name, i, "opened:", cap.isOpened(), "frame:", ok,
              "brightness:", None if f is None else round(float(f.mean()), 1))
        cap.release()