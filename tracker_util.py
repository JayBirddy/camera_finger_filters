import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
import threading, time

TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

ALPHA = 0.15  # 0 = invisible, 1 = solid
WHITE = (255, 255, 255)

PIP = {8: 6, 12: 10}  # index and middle: tip -> PIP joint

twist = False

state = {}

enabled = {4: True, 8: True, 12: True}  # thumb, index, middle


def set_tip(tip, on):
    if tip in enabled:
        enabled[tip] = on


def ratio(hd, tip, w, h):
    P = lambda i: np.array([hd[i].x * w, hd[i].y * h, hd[i].z * w])
    d = lambda a, b: np.linalg.norm(P(a) - P(b))
    return d(4, 17) / d(3, 17) if tip == 4 else d(0, tip) / d(0, PIP[tip])


def draw_shape(img, overlay, hands, w, h):
    hands = sorted(hands, key=lambda hd: hd[0].x)[:2]
    pts = []
    for n, hd in enumerate(hands):
        order = [4, 8, 12] if (n == 0 or twist) else [12, 8, 4]
        for tip in order:
            if enabled[tip] and on_screen(hd[tip]) and visible((n, tip), ratio(hd, tip, w, h)):
                pts.append([int(hd[tip].x * w), int(hd[tip].y * h)])
    pts = np.array(pts, np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(overlay, [pts], WHITE)
        cv2.polylines(overlay, [pts], True, WHITE, 2)
    elif len(pts) == 2:
        cv2.line(overlay, tuple(int(v) for v in pts[0]), tuple(int(v) for v in pts[1]), WHITE, 2)
    for p in pts:
        cv2.circle(overlay, (int(p[0]), int(p[1])), 6, WHITE, -1)

if not os.path.exists(MODEL):
    urllib.request.urlretrieve(URL, MODEL)

def make_landmarker():
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    )


class Camera:
    def __init__(self, cam=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(cam, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.running = None, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.01)

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()

class Detector:
    def __init__(self, camera, det_width=480):
        self.camera, self.det_width = camera, det_width
        self.result, self.running = [], True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        lm = make_landmarker()
        last, t0, last_ts = None, time.monotonic(), -1
        try:
            while self.running:
                img = self.camera.frame
                if img is None or img is last:
                    time.sleep(0.005)
                    continue
                last = img
                h, w = img.shape[:2]
                small = cv2.resize(img, (self.det_width, int(h * self.det_width / w)))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                ts = max(int((time.monotonic() - t0) * 1000), last_ts + 1)
                last_ts = ts
                res = lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                self.result = res.hand_landmarks
        finally:
            lm.close()

def toggle():
    global twist
    twist = not twist


def on_screen(l):
    return 0 <= l.x <= 1 and 0 <= l.y <= 1

def ratio(hd, tip, w, h):
    P = lambda i: np.array([hd[i].x * w, hd[i].y * h, hd[i].z * w])
    d = lambda a, b: np.linalg.norm(P(a) - P(b))
    return d(0, 8) / d(0, 6) if tip == 8 else d(4, 17) / d(3, 17)


def visible(key, r, enter=1.15, leave=1.0):
    state[key] = r > (leave if state.get(key) else enter)
    return state[key]


def frames(cam=0, fps=24, quality=75):
    camera = Camera(cam)
    det = Detector(camera)
    period, last = 1 / fps, None
    try:
        while True:
            t = time.time()
            img = camera.frame
            if img is None or img is last:
                time.sleep(0.003)
                continue
            last = img
            img = img.copy()
            h, w = img.shape[:2]
            hands = det.result
            if hands:
                overlay = img.copy()
                draw_shape(img, overlay, hands, w, h)
                img = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)
            yield cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
            time.sleep(max(0, period - (time.time() - t)))
    finally:
        det.running = False
        camera.release()