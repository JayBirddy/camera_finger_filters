import json
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

# --- control panel state (read by tracker_util) ---
twist = False                            # True folds the polygon into a bowtie
enabled = {4: True, 8: True, 12: True}   # thumb, index, middle fingertips
filter_name = "none"                     # "none", "grayscale", "sepia"

last_pts = None   # newest live polygon (set by the producer each frame)
locked = []       # confirmed regions: [(pts, filter_name), ...]
MAX_LOCKED = 8


# --- filters (BGR in, BGR out) ---
SEPIA = np.array([[0.131, 0.534, 0.272],   # B' from (B, G, R)
                  [0.168, 0.686, 0.349],   # G'
                  [0.189, 0.769, 0.393]])  # R'


def grayscale(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def sepia(img):
    return cv2.transform(img, SEPIA)  # uint8 output saturates at 255


FILTERS = {"grayscale": grayscale, "sepia": sepia}


def apply_filter(img, pts, name=None):
    """Filter img in place, only inside polygon pts (Nx2 int32). name=None uses the live filter."""
    fn = FILTERS.get(name or filter_name)
    if fn is None or pts is None or len(pts) < 3:
        return
    x, y, w, h = cv2.boundingRect(pts)
    roi = img[y:y + h, x:x + w]  # view into img
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts - np.array([x, y], np.int32)], 255)
    np.copyto(roi, fn(roi), where=(mask > 0)[..., None])


# --- setters ---
def set_tip(tip, on):
    if tip in enabled:
        enabled[tip] = on


def set_twist(on):
    global twist
    twist = on


def set_filter(name):
    global filter_name
    if name != "none" and name not in FILTERS:
        raise ValueError(name)
    filter_name = name


# --- lock / undo / clear (voice commands) ---
def lock():
    pts = last_pts
    if filter_name == "none":
        return False, "pick a filter first"
    if pts is None or len(pts) < 3:
        return False, "no polygon visible"
    if len(locked) >= MAX_LOCKED:
        return False, f"limit of {MAX_LOCKED} regions reached"
    locked.append((pts.copy(), filter_name))
    return True, f"locked {filter_name} region"


def undo():
    if not locked:
        return False, "nothing to undo"
    locked.pop()
    return True, "removed last region"


def clear():
    locked.clear()
    return True, "cleared all regions"


JSON_ROUTES = {"/lock": lock, "/undo": undo, "/clear": clear}


# --- HTTP routes ---
def handle(handler):
    """Handle control-panel routes. Returns True if the request was handled."""
    u = urlparse(handler.path)
    q = parse_qs(u.query)

    if u.path in JSON_ROUTES:
        ok, msg = JSON_ROUTES[u.path]()
        body = json.dumps({"ok": ok, "msg": msg, "count": len(locked)}).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        return True

    try:
        if u.path == "/twist":
            set_twist(q["on"][0] == "1")
        elif u.path == "/set":
            set_tip(int(q["tip"][0]), q["on"][0] == "1")
        elif u.path == "/filter":
            set_filter(q["name"][0])
        else:
            return False
    except (KeyError, ValueError):
        handler.send_error(400)
        return True
    handler.send_response(204)
    handler.end_headers()
    return True