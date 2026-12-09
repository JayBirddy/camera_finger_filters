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

from types import SimpleNamespace
from collections import deque

PAD = 0.15  # border added on every side of the detection image, as a fraction of det_width

OFF = 0.4                  # accept tips up to 40% of the frame outside the image
EDGE = 0.05                # within 5% of a border counts as "at the edge"
HOLD, HOLD_EDGE = 0.25, 1.5   # seconds a lost vertex persists (interior / at an edge)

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
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.15,
            min_tracking_confidence=0.15
        )
    )


# camera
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


# detector
class Detector:
    def __init__(self, camera, det_width=480, max_hz=60):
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
                pad = int(self.det_width * PAD)
                padded = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
                ts = max(int((start - t0) * 1000), last_ts + 1)
                last_ts = ts
                res = lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                sh, sw = small.shape[:2]
                Hp, Wp = padded.shape[:2]

                # map landmarks back to the unpadded frame, so nothing downstream changes
                self.result = [[SimpleNamespace(x=(l.x * Wp - pad) / sw,
                                                y=(l.y * Hp - pad) / sh,
                                                z=l.z * Wp / sw) for l in hand]
                            for hand in res.hand_landmarks]
                self.last_run = time.time()
                self.det_ms = (time.monotonic() - start) * 1000
                time.sleep(max(0, self.period - (time.monotonic() - start)))
        finally:
            lm.close()


# drawing
state = {}  # visibility hysteresis, keyed by (hand index, tip)

def in_view(l, m=OFF):
    return -m <= l.x <= 1 + m and -m <= l.y <= 1 + m

def at_edge(l):
    return not (EDGE <= l.x <= 1 - EDGE and EDGE <= l.y <= 1 - EDGE)

def ratio(hd, tip, w, h):
    """Finger extension: >1 means extended, <1 means curled / hidden."""
    P = lambda i: np.array([hd[i].x * w, hd[i].y * h, hd[i].z * w])
    d = lambda a, b: np.linalg.norm(P(a) - P(b))
    return d(4, 17) / d(3, 17) if tip == 4 else d(0, tip) / d(0, PIP[tip])


def visible(key, r, enter=1.05, leave=0.9):
    state[key] = r > (leave if state.get(key) else enter)
    return state[key]

track = {}     # (slot, tip) -> {"p": position, "t": last seen, "slot": s, "rank": r}
HOLD = 0.25    # seconds a lost fingertip stays in the polygon
SMOOTH = 0.5   # EMA weight of the new sample (1 = no smoothing)

def draw_shape(img, overlay, hands, w, h):
    now = time.time()
    hands = sorted(hands, key=lambda hd: hd[0].x)[:2]
    for slot, hd in enumerate(hands):
        order = [4, 8, 12] if (slot == 0 or cp.twist) else [12, 8, 4]
        for rank, tip in enumerate(order):
            l, key = hd[tip], (slot, tip)
            if not (cp.enabled[tip] and in_view(l)):
                continue
            edge = at_edge(l)
            if not (edge or visible(key, ratio(hd, tip, w, h))):
                continue
            p = np.array([min(max(l.x, 0), 1) * (w - 1), min(max(l.y, 0), 1) * (h - 1)])
            old = track.get(key)
            if old and now - old["t"] < (HOLD_EDGE if old["edge"] else HOLD):
                p = SMOOTH * p + (1 - SMOOTH) * old["p"]
            track[key] = {"p": p, "t": now, "slot": slot, "rank": rank, "edge": edge}

    for k in [k for k, v in track.items() if now - v["t"] >= (HOLD_EDGE if v["edge"] else HOLD)]:
        del track[k]
    live = sorted(((v["slot"], v["rank"], v["p"]) for (s, tip), v in track.items() if cp.enabled[tip]),
                  key=lambda e: (e[0], e[1]))
    pts = [[int(p[0]), int(p[1])] for _, _, p in live]

    dots = pts
    if sum(cp.enabled.values()) == 1 and len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        if abs(x1 - x2) > 2 and abs(y1 - y2) > 2:
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    pts = np.array(pts, np.int32).reshape(-1, 2)
    dots = np.array(dots, np.int32).reshape(-1, 2)
    if len(pts) >= 3:
        cv2.fillPoly(overlay, [pts], WHITE)
        cv2.polylines(overlay, [pts], True, WHITE, 2)
    elif len(pts) == 2:
        cv2.line(overlay, tuple(int(v) for v in pts[0]), tuple(int(v) for v in pts[1]), WHITE, 2)
    for p in dots:
        cv2.circle(overlay, (int(p[0]), int(p[1])), 6, WHITE, -1)
    return pts

# producer
_lock = threading.Lock()
_producer = None

PINCH_ON, PINCH_OFF = 0.30, 0.50   # thumb-index gap / palm width: closes below ON, opens above OFF
PINCH_HOLD = 0.15                  # seconds the pinch must persist
LEAD = 0.40                        # lock the polygon from this long before the pinch began
COOLDOWN = 1.5                     # seconds between locks
REQUIRE_ALL = True                 # True: every visible hand must pinch; False: any one hand


def pinch_ratio(hd, w, h):
    P = lambda i: np.array([hd[i].x * w, hd[i].y * h])
    return np.linalg.norm(P(4) - P(8)) / (np.linalg.norm(P(5) - P(17)) + 1e-6)


class PinchLock:
    def __init__(self):
        self.state, self.since, self.armed, self.last = {}, None, True, 0.0
        self.hist = deque(maxlen=96)          # (time, polygon) for the last few seconds

    def update(self, hands, pts, w, h, now):
        self.hist.append((now, pts))
        hands = sorted(hands, key=lambda hd: hd[0].x)[:2]
        flags = []
        for slot, hd in enumerate(hands):
            on = pinch_ratio(hd, w, h) < (PINCH_OFF if self.state.get(slot) else PINCH_ON)
            self.state[slot] = on
            flags.append(on)
        ok = flags and (all(flags) if REQUIRE_ALL else any(flags))
        if not cp.pinch_enabled or not ok:
            self.since, self.armed = None, True       # releasing re-arms
            return
        if self.since is None:
            self.since = now
        if self.armed and now - self.since >= PINCH_HOLD and now - self.last > COOLDOWN:
            self.armed, self.last = False, now
            src = next((p for t, p in reversed(self.hist)
                        if t <= self.since - LEAD and p is not None and len(p) >= 3), None)
            cp.note(*cp.lock(src))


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
        self.pinch = PinchLock()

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
            cp.frame_t += 1
            h, w = img.shape[:2]

            # confirmed (locked) regions persist, with or without hands in view
            for lp, name in list(cp.locked):
                cp.apply_filter(img, lp, name)

            # live polygon from the hands
            pts = None
            hands = self.det.result
            if hands or track:
                overlay = img.copy()
                pts = draw_shape(img, overlay, hands, w, h)
                img = cv2.addWeighted(overlay, ALPHA, img, 1 - ALPHA, 0)
                cp.apply_filter(img, pts)
            cp.last_pts = pts
            self.pinch.update(hands or [], pts, w, h, time.time())

            if time.time() < cp.flash_until and cp.locked:
                cv2.polylines(img, [cp.locked[-1][0]], True, WHITE, 4)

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
            "event": cp.event,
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