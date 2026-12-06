import os
import threading
import time
import urllib.request
import sys

os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

import control_panel as cp

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

ALPHA = 0.15              # overlay opacity (0 = invisible, 1 = solid)
WHITE = (255, 255, 255)
PIP = {8: 6, 12: 10}      # index / middle: tip -> PIP joint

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


# ---------------------------------------------------------------- camera
class Camera:
    """Reads continuously, keeps only the newest frame, restarts itself if frames stop."""

    def __init__(self, cam=0, width=1280, height=720):
        self.cam, self.size = cam, (width, height)
        self.frame, self.running = None, True
        self.last_ok, self.gen, self.restarts, self.fails = time.time(), 0, 0, 0
        self._start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _start(self):
        self.gen += 1
        self.last_ok = time.time()
        threading.Thread(target=self._loop, args=(self.gen,), daemon=True).start()

    def _loop(self, gen):
        backend = (cv2.CAP_AVFOUNDATION if sys.platform == "darwin"
           else cv2.CAP_DSHOW if sys.platform == "win32"
           else cv2.CAP_ANY)
        cap = cv2.VideoCapture(self.cam, backend)
        if not cap.isOpened():
            print(f"camera {self.cam} failed to open (wrong index, in use, or blocked)", flush=True)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            while self.running and gen == self.gen:
                ok, f = cap.read()
                if ok and gen == self.gen:
                    self.frame, self.last_ok = f, time.time()
                elif not ok:
                    self.fails += 1
                    time.sleep(0.01)
        finally:
            cap.release()

    def _watchdog(self):
        while self.running:
            time.sleep(0.5)
            if time.time() - self.last_ok > 2:
                self.restarts += 1
                print("camera stalled; reopening", flush=True)
                self._start()
                time.sleep(2)

    def release(self):
        self.running = False


# -------------------------------------------------------------- detector
class Detector:
    def __init__(self, camera, det_width=480, max_hz=20):
        self.camera, self.det_width = camera, det_width
        self.period = 1 / max_hz
        self.result, self.running = [], True
        self.last_run, self.det_ms = time.time(), 0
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
                start = time.monotonic()
                h, w = img.shape[:2]
                small = cv2.resize(img, (self.det_width, int(h * self.det_width / w)))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                ts = max(int((start - t0) * 1000), last_ts + 1)
                last_ts = ts
                res = lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                self.result = res.hand_landmarks
                self.last_run = time.time()
                self.det_ms = (time.monotonic() - start) * 1000
                time.sleep(max(0, self.period - (time.monotonic() - start)))
        finally:
            lm.close()


# --------------------------------------------------------------- drawing
state = {}  # visibility hysteresis, keyed by (hand index, tip)


def on_screen(l):
    return 0 <= l.x <= 1 and 0 <= l.y <= 1


def ratio(hd, tip, w, h):
    """Finger extension: >1 means extended, <1 means curled / hidden."""
    P = lambda i: np.array([hd[i].x * w, hd[i].y * h, hd[i].z * w])
    d = lambda a, b: np.linalg.norm(P(a) - P(b))
    return d(4, 17) / d(3, 17) if tip == 4 else d(0, tip) / d(0, PIP[tip])


def visible(key, r, enter=1.15, leave=1.0):
    state[key] = r > (leave if state.get(key) else enter)
    return state[key]


def draw_shape(img, overlay, hands, w, h):
    """Draws the polygon on overlay and returns its vertices (Nx2 int32)."""
    hands = sorted(hands, key=lambda hd: hd[0].x)[:2]
    pts = []
    for n, hd in enumerate(hands):
        order = [4, 8, 12] if (n == 0 or cp.twist) else [12, 8, 4]
        for tip in order:
            if cp.enabled[tip] and on_screen(hd[tip]) and visible((n, tip), ratio(hd, tip, w, h)):
                pts.append([int(hd[tip].x * w), int(hd[tip].y * h)])
    pts = np.array(pts, np.int32).reshape(-1, 2)
    if len(pts) >= 3:
        cv2.fillPoly(overlay, [pts], WHITE)
        cv2.polylines(overlay, [pts], True, WHITE, 2)
    elif len(pts) == 2:
        cv2.line(overlay, tuple(int(v) for v in pts[0]), tuple(int(v) for v in pts[1]), WHITE, 2)
    for p in pts:
        cv2.circle(overlay, (int(p[0]), int(p[1])), 6, WHITE, -1)
    return pts


# -------------------------------------------------------------- producer
_lock = threading.Lock()
_producer = None


class Producer:
    """One camera, one detector, one encoder, shared by all clients.
    Shuts everything down (camera light off) after `idle` seconds with no clients."""

    def __init__(self, cam=0, fps=24, quality=70, idle=3):
        self.camera = Camera(cam)
        self.det = Detector(self.camera)
        self.period, self.quality, self.idle = 1 / fps, quality, idle
        self.jpg, self.seq, self.last_frame = None, 0, time.time()
        self.brightness, self.sent, self.send_ms = 255.0, 0, 0.0
        self.clients, self.idle_since, self.running = 0, time.time(), True
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def add(self):
        with self.cond:
            self.clients += 1

    def remove(self):
        with self.cond:
            self.clients -= 1
            if self.clients <= 0:
                self.clients = 0
                self.idle_since = time.time()

    def close(self):
        global _producer
        self.running = False
        self.det.running = False
        self.camera.release()
        with _lock:
            if _producer is self:
                _producer = None
        with self.cond:
            self.cond.notify_all()

    def _loop(self):
        last = None
        while self.running:
            if self.clients == 0 and time.time() - self.idle_since > self.idle:
                break
            t = time.time()
            img = self.camera.frame
            if img is None or img is last:
                time.sleep(0.003)
                continue
            last = img
            self.brightness = float(img[::16, ::16].mean())  # ~0 means black frames
            img = img.copy()
            h, w = img.shape[:2]

            # confirmed (locked) regions persist, with or without hands in view
            for lp, name in list(cp.locked):
                cp.apply_filter(img, lp, name)

            # live polygon from the hands
            pts = None
            hands = self.det.result
            if hands:
                overlay = img.copy()
                pts = draw_shape(img, overlay, hands, w, h)
                img = cv2.addWeighted(overlay, ALPHA, img, 1 - ALPHA, 0)
                cp.apply_filter(img, pts)
            cp.last_pts = pts

            jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()
            with self.cond:
                self.jpg, self.seq = jpg, self.seq + 1
                self.cond.notify_all()
            self.last_frame = time.time()
            time.sleep(max(0, self.period - (time.time() - t)))
        self.close()

    def wait(self, seq):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq or not self.running, timeout=2)
            return self.jpg, self.seq

    def stats(self):
        now = time.time()
        return {
            "running": self.running,
            "clients": self.clients,
            "seq": self.seq,
            "frame_age": now - self.last_frame,
            "camera_age": now - self.camera.last_ok,
            "camera_fails": self.camera.fails,
            "camera_restarts": self.camera.restarts,
            "detect_age": now - self.det.last_run,
            "detect_ms": round(self.det.det_ms, 1),
            "brightness": round(self.brightness, 1),
            "sent": self.sent,
            "send_ms": round(self.send_ms, 1),
            "hands": len(self.det.result),
            "locked": len(cp.locked),
        }


def get_producer():
    global _producer
    with _lock:
        if _producer is None or not _producer.running:
            _producer = Producer()
        _producer.idle_since = time.time()
        return _producer


def peek_stats():
    p = _producer
    return p.stats() if p else {"running": False}


def peek_jpg():
    p = _producer
    return p.jpg if p else None