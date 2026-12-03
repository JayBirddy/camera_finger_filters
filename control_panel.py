from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

# --- control panel state (read by tracker_util) ---
twist = False                            # True folds the polygon into a bowtie
enabled = {4: True, 8: True, 12: True}   # thumb, index, middle fingertips
filter_name = "none"                     # "none", "grayscale", "sepia"


# --- filters (BGR in, BGR out) ---
SEPIA = np.array([[0.131, 0.534, 0.272],   # B' from (B, G, R)
                  [0.168, 0.686, 0.349],   # G'
                  [0.189, 0.769, 0.393]])  # R'


def grayscale(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def sepia(img):
    return cv2.transform(img, SEPIA)  # uint8 output saturates at 255


FILTERS = {"grayscale": grayscale, "sepia": sepia}


def apply_filter(img, pts):
    """Filter img in place, only inside polygon pts (Nx2 int32)."""
    fn = FILTERS.get(filter_name)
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


# --- HTTP routes ---
def handle(handler):
    """Handle control-panel routes. Returns True if the request was handled."""
    u = urlparse(handler.path)
    q = parse_qs(u.query)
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