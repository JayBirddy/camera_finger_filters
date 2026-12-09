import functools
import inspect
import json
from functools import lru_cache
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np
from scipy.spatial import cKDTree  # only used by the mosaic filter
import time

# --- control panel state (read by tracker_util) ---
twist = False                            # True folds the polygon into a bowtie
enabled = {4: False, 8: True, 12: False} # thumb, index, middle fingertips   # thumb, index, middle fingertips
chain = []                               # live filter chain: [(filter_name, params), ...]; [] = no filter
filter_name = "none"                     # "none" when chain is empty, else "custom" (kept for older code)
MAX_CHAIN = 16
frame_t = 0                              # frame counter; the producer bumps this each frame so
                                         # animated filters (wave, scanline scroll, grain...) move

last_pts = None   # newest live polygon (set by the producer each frame)
locked = []       # confirmed regions: [(pts, chain), ...]
MAX_LOCKED = 8

pinch_enabled = True
event = {"id": 0, "ok": True, "msg": ""}   # last gesture result; the page watches this to beep
flash_until = 0.0                          # producer outlines the newest locked region until then

def set_pinch(on):
    global pinch_enabled
    pinch_enabled = on


def note(ok, msg):
    global event
    event = {"id": event["id"] + 1, "ok": ok, "msg": msg}


# --- filters constants ---
SEPIA = np.array([[0.131, 0.534, 0.272],   # B' from (B, G, R)
                  [0.168, 0.686, 0.349],   # G'
                  [0.189, 0.769, 0.393]])  # R'

_BAYER4 = (1 / 16) * np.array([[0, 8, 2, 10],
                               [12, 4, 14, 6],
                               [3, 11, 1, 9],
                               [15, 7, 13, 5]], dtype=np.float32)


# --- filters Helpers ---


def _f32(fn):
    """Run fn on a float32 [0,1] BGR image; convert back to uint8 afterwards."""
    @functools.wraps(fn)
    def wrapper(img, *a, **kw):
        x = img.astype(np.float32) / 255.0
        out = fn(x, *a, **kw)
        return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return wrapper


def _luma(x):
    """BGR float -> (H, W) luma."""
    return x[..., 0] * 0.114 + x[..., 1] * 0.587 + x[..., 2] * 0.299


def _bgr(rgb):
    return np.array(rgb[::-1], np.float32) / 255.0


def _row_shift(img, shifts):
    """Circularly shift row y of img by shifts[y] pixels."""
    h, w = img.shape[:2]
    cols = (np.arange(w)[None, :] - np.asarray(shifts)[:, None]) % w
    return img[np.arange(h)[:, None], cols]


def _warp(x, dx, dy, border=cv2.BORDER_REFLECT):
    """Sample x at (col + dx, row + dy)."""
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(x, xx + dx.astype(np.float32), yy + dy.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=border)


def _rint(rng, lo, hi):
    """rng.integers(lo, hi) that never errors on tiny ROIs."""
    lo = int(lo)
    return int(rng.integers(lo, max(lo + 1, int(hi))))


# --- Color Filters ---
def grayscale(img, strength=1.0):
    g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return g if strength >= 1 else cv2.addWeighted(img, 1 - strength, g, strength, 0)


def sepia(img, strength=1.0):
    s = cv2.transform(img, SEPIA)  # uint8 output saturates at 255
    return s if strength >= 1 else cv2.addWeighted(img, 1 - strength, s, strength, 0)


@lru_cache(maxsize=16)
def _gradient_lut(stops, positions):
    s = np.array(stops, np.float32)[:, ::-1] / 255.0          # RGB -> BGR
    pos = np.linspace(0, 1, len(s)) if positions is None else np.array(positions, np.float32)
    xs = np.linspace(0, 1, 256)
    return np.stack([np.interp(xs, pos, s[:, c]) for c in range(3)], axis=1).astype(np.float32)


@_f32
def gradient_map(x, stops=((64, 13, 115), (255, 64, 179), (51, 242, 255)),
                 positions=None, strength=1.0):
    """Map brightness onto a color gradient. stops: RGB tuples dark->light; positions: 0-1 per stop."""
    stops = tuple(tuple(s) for s in stops)
    positions = None if positions is None else tuple(positions)
    lut = _gradient_lut(stops, positions)
    mapped = lut[(np.clip(_luma(x), 0, 1) * 255).astype(np.uint8)]
    return x + (mapped - x) * strength


@_f32
def split_tone(x, shadow=(0, 217, 204), highlight=(255, 26, 204), strength=0.45, low=0.2, high=0.8):
    """Tint shadows one color and highlights another (smooth transition between low..high luma)."""
    luma = _luma(x)[..., None]
    s = np.clip((luma - low) / max(high - low, 1e-6), 0, 1)
    s = s * s * (3 - 2 * s)
    tone = _bgr(shadow) * (1 - s) + _bgr(highlight) * s
    return (1 - strength) * x + strength * tone * (0.4 + 1.2 * luma)


@_f32
def saturation(x, amount=1.5):
    """1 = unchanged, 0 = gray, >1 = more vivid."""
    g = _luma(x)[..., None]
    return g + (x - g) * amount


# --- Resolution / Retro Filters ---
@_f32
def pixelate(x, block=3):
    h, w = x.shape[:2]
    block = max(1, int(block))
    small = cv2.resize(x, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)



@_f32
def dither(x, levels=4, block=4):
    """Downscale by `block`, ordered (Bayer) dither to `levels` per channel, upscale with hard pixels."""
    h, w = x.shape[:2]
    block = max(1, int(block))
    lw, lh = max(1, w // block), max(1, h // block)
    small = cv2.resize(x, (lw, lh), interpolation=cv2.INTER_AREA)
    bayer = np.tile(_BAYER4, (lh // 4 + 1, lw // 4 + 1))[:lh, :lw, None]
    n = max(2, int(levels)) - 1
    q = np.clip(np.floor(small * n + bayer), 0, n) / n
    return cv2.resize(q, (w, h), interpolation=cv2.INTER_NEAREST)


@_f32
def scanlines(x, period=3, thickness=1, darkness=0.3, offset=0, speed=0.0, t=0):
    """Darken `thickness` rows out of every `period`. speed = rows/frame the bands crawl downward."""
    y = np.arange(x.shape[0])
    mask = ((y + int(speed * t) - offset) % max(1, int(period))) < thickness
    out = x.copy()
    out[mask] *= 1 - darkness
    return out


@_f32
def vignette(x, strength=0.45):
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    return x * (1 - strength * np.clip(r2 / 2, 0, 1))[..., None]


# ---------------- blur / sharpen / glow ----------------
@_f32
def sharpen(x, radius=2.0, amount=1.0):
    """Unsharp mask. radius = blur sigma in px."""
    return x + amount * (x - cv2.GaussianBlur(x, (0, 0), max(radius, 1e-3)))


@_f32
def bloom(x, threshold=0.7, sigma=0.02, strength=0.6, mode="screen"):
    """Blur the bright parts and blend them back. sigma is frac of width; mode 'screen' or 'add'."""
    w = x.shape[1]
    bright = np.clip(x - threshold, 0, None) / max(1 - threshold, 1e-6)
    glow = cv2.GaussianBlur(bright, (0, 0), max(1.0, sigma * w))
    if mode == "add":
        return x + strength * glow
    return 1 - (1 - x) * (1 - strength * np.clip(glow, 0, 1))


@_f32
def chroma_blur(x, sigma=0.0125, desat=0.8):
    """VHS-style horizontal color smear: blur chroma only, luma stays sharp. sigma is frac of width."""
    w = x.shape[1]
    s = max(2.0, sigma * w)
    k = int(s * 6) | 1
    ycc = cv2.cvtColor(x, cv2.COLOR_BGR2YCrCb)
    for c in (1, 2):
        blurred = cv2.GaussianBlur(ycc[..., c], (k, 1), s)
        ycc[..., c] = 0.5 + (blurred - 0.5) * desat
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


@_f32
def edges(x, color=(26, 230, 255), strength=1.0, blur=1.0):
    """Add glowing colored edges (Sobel, normalised so strong edges hit ~1)."""
    g = cv2.GaussianBlur(_luma(x), (0, 0), max(blur, 1e-3))
    e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    e = np.clip(e / (np.percentile(e, 99) + 1e-6), 0, 1)
    return x + strength * e[..., None] * _bgr(color)


# ---------------- grain / noise / film ----------------
@_f32
def grain(x, amount=0.05, size=0.6, seed=0, t=0):
    """Film grain. amount = noise std, size = blur sigma of the noise in px (bigger = coarser)."""
    rng = np.random.default_rng((seed, t))
    n = rng.normal(0, amount, x.shape[:2]).astype(np.float32)
    if size > 0:
        n = cv2.GaussianBlur(n, (0, 0), size)
    return x + n[..., None]


@_f32
def dust(x, count=12, opacity=(0.15, 0.35), size=2, seed=0, t=0):
    """Random dark/light specks. count is the average number per frame."""
    h, w = x.shape[:2]
    rng = np.random.default_rng((seed, t))
    out = x.copy()
    for _ in range(rng.poisson(count)):
        cx, cy = _rint(rng, 0, w), _rint(rng, 0, h)
        s = _rint(rng, 1, size + 1)
        a = rng.uniform(*opacity)
        tone = 0.05 if rng.random() < 0.5 else 0.95
        out[cy:cy + s, cx:cx + s] = (1 - a) * out[cy:cy + s, cx:cx + s] + a * tone
    return out


@_f32
def flicker(x, amount=0.03, dip_chance=0.0, dip_range=(0.4, 0.7), seed=0, t=0):
    """Per-frame brightness jitter, plus occasional hard dips (dip_chance per frame)."""
    rng = np.random.default_rng((seed, t))
    g = 1 + rng.normal(0, amount)
    if rng.random() < dip_chance:
        g *= rng.uniform(*dip_range)
    return x * g


# ---------------- channel / lens ----------------
@_f32
def ghost(x, shift=0.025, mix=0.4, channel="r"):
    """Blend a horizontally shifted copy of one channel ('r','g','b') back in. shift is frac of width."""
    c = {"b": 0, "g": 1, "r": 2}[channel]
    out = x.copy()
    moved = np.roll(x[..., c], int(round(shift * x.shape[1])), axis=1)
    out[..., c] = (1 - mix) * x[..., c] + mix * moved
    return out


@lru_cache(maxsize=4)
def _ca_maps(h, w, linear, quad):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    dy, dx = yy - cy, xx - cx
    r2 = (dx ** 2 + dy ** 2) / (cx ** 2 + cy ** 2 + 1e-6)
    out = []
    for sign in (+1, -1):                      # red grows, blue shrinks
        s = 1 + sign * (linear + quad * r2)
        out.append(((cx + dx * s).astype(np.float32), (cy + dy * s).astype(np.float32)))
    return out, (np.clip(r2, 0, 1) ** 1.5).astype(np.float32)


@_f32
def chromatic_aberration(x, linear=0.002, quad=0.012, fringe_blur=1.5):
    """Lens fringing: red/blue magnified differently, growing toward the edges."""
    h, w = x.shape[:2]
    (red_map, blue_map), wgt = _ca_maps(h, w, float(linear), float(quad))
    out = x.copy()
    for c, (mx, my) in ((2, red_map), (0, blue_map)):
        ch = cv2.remap(x[..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if fringe_blur > 0:
            ch = ch * (1 - wgt) + cv2.GaussianBlur(ch, (0, 0), fringe_blur) * wgt
        out[..., c] = ch
    return out


# ---------------- warps ----------------
@_f32
def wave(x, amplitude=0.0125, frequency=3.0, speed=0.02, t=0):
    """Horizontal sine row-shift. amplitude is frac of width, frequency = cycles per frame height,
    speed = cycles/frame of drift."""
    h, w = x.shape[:2]
    y = np.arange(h)
    shifts = np.round(amplitude * w * np.sin(2 * np.pi * (frequency * y / h + speed * t))).astype(int)
    return _row_shift(x, shifts)


@lru_cache(maxsize=8)
def _drops(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        tau = rng.uniform(25, 50)
        # (cx, cy, phase, period, tau, speed, wavelength, amplitude)   spatial values are frac of width
        out.append((rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 4 * tau), 4 * tau, tau,
                    rng.uniform(0.006, 0.012), rng.uniform(0.03, 0.25), rng.uniform(0.006, 0.14)))
    return out


@_f32
def ripples(x, drops=12, amplitude=1.0, speed=1.0, wobble=0.004, seed=0, t=0):
    """Water-drop ripples plus a gentle whole-frame wobble (wobble = frac of width, 0 = off).
    Drops respawn on a loop, so it is stateless: same (seed, t) -> same frame."""
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = np.zeros((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    for cx, cy, phase, period, tau, spd, wl, amp in _drops(int(drops), int(seed)):
        age = (t + phase) % period
        cx, cy = cx * w, cy * h
        r = np.hypot(xx - cx, yy - cy)
        d = r - spd * w * speed * age
        wlp = wl * w
        mag = amplitude * amp * w * np.exp(-age / tau) * np.exp(-(d / (1.5 * wlp)) ** 2) * np.sin(2 * np.pi * d / wlp)
        r = np.maximum(r, 1e-3)
        dx += mag * (xx - cx) / r
        dy += mag * (yy - cy) / r
    a = wobble * w
    dx += a * np.sin(2 * np.pi * (1.2 * yy / h + 0.020 * t))
    dy += a * np.sin(2 * np.pi * (0.8 * xx / w + 0.017 * t + 0.3))
    return _warp(x, dx, dy)


# ---------------- glitch ----------------
@_f32
def glitch_slabs(x, count=5, min_shift=0.03, max_shift=0.15, min_height=0.025, max_height=0.125,
                 seed=0, t=0):
    """Horizontal slabs of rows thrown sideways; re-rolled every 2 frames. Sizes are frac of frame."""
    h, w = x.shape[:2]
    rng = np.random.default_rng((seed, t // 2))
    shifts = np.zeros(h, dtype=int)
    for _ in range(_rint(rng, min(2, count), count + 1)):
        top = _rint(rng, 0, h)
        height = _rint(rng, max(1, h * min_height), h * max_height)
        shifts[top:top + height] = int(rng.choice([-1, 1]) * rng.uniform(min_shift, max_shift) * w)
    return _row_shift(x, shifts)


@_f32
def pixel_sort(x, bands=5, band_height=10, threshold=(0.45, 0.65), seed=0, t=0):
    """Sort runs of bright pixels by brightness inside a few random bands of rows."""
    h, w = x.shape[:2]
    rng = np.random.default_rng((seed, t))
    out = x.copy()
    luma = _luma(x)
    thr = rng.uniform(*threshold)
    for _ in range(_rint(rng, min(2, bands), bands + 1)):
        top = _rint(rng, 0, h)
        band = _rint(rng, 2, band_height)
        desc = rng.random() < 0.5
        for y in range(top, min(h, top + band)):
            m = luma[y] > thr
            d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
            for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                if e - s < 3:
                    continue
                order = np.argsort(luma[y, s:e])
                out[y, s:e] = out[y, s:e][order[::-1] if desc else order]
    return out


@lru_cache(maxsize=4)
def _cells(h, w, n, seed):
    rng = np.random.default_rng(seed)
    seeds = np.column_stack([rng.uniform(0, h, n), rng.uniform(0, w, n)])
    yy, xx = np.mgrid[0:h, 0:w]
    labels = cKDTree(seeds).query(np.column_stack([yy.ravel(), xx.ravel()]))[1]
    return labels, np.maximum(np.bincount(labels, minlength=n), 1)


@_f32
def mosaic(x, cell_area=1000, seed=0, strength=1.0):
    """Stained-glass: random Voronoi cells filled with their average color. cell_area = px^2 per cell."""
    h, w = x.shape[:2]
    n = max(1, h * w // max(1, int(cell_area)))
    labels, counts = _cells(h, w, n, int(seed))
    flat = x.reshape(-1, 3)
    means = np.stack([np.bincount(labels, weights=flat[:, c], minlength=n) / counts
                      for c in range(3)], axis=1)
    return x + (means[labels].reshape(h, w, 3).astype(np.float32) - x) * strength


FILTERS = {
    # color
    "grayscale": grayscale, "sepia": sepia, "gradient_map": gradient_map,
    "split_tone": split_tone, "saturation": saturation,
    # retro / resolution
    "pixelate": pixelate, "dither": dither, "scanlines": scanlines, "vignette": vignette,
    # sharpen / glow / edges / smear
    "sharpen": sharpen, "bloom": bloom, "chroma_blur": chroma_blur, "edges": edges,
    # grain / lens
    "grain": grain, "dust": dust, "flicker": flicker,
    "ghost": ghost, "chromatic_aberration": chromatic_aberration,
    # warps
    "wave": wave, "ripples": ripples,
    # glitch / stylize
    "glitch_slabs": glitch_slabs, "pixel_sort": pixel_sort, "mosaic": mosaic,
}

# filters whose signature has a `t` param get frame_t injected automatically
_TIME_AWARE = {n for n, f in FILTERS.items() if "t" in inspect.signature(f).parameters}


def filter_defaults(name):
    """{param: default} for a filter, handy for building UI sliders / presets."""
    return {k: v.default for k, v in inspect.signature(FILTERS[name]).parameters.items()
            if k != "img" and k != "x" and k != "t" and v.default is not inspect.Parameter.empty}


# --- presets: the high-level looks, expressed as ordered chains of low-level filters ---


PRESETS = {
    "vaporwave": [
        ("gradient_map", {"stops": ((64, 13, 115), (255, 64, 179), (51, 242, 255)),
                          "positions": (0.0, 0.5, 1.0)}),
        ("ghost", {"shift": 0.025, "mix": 0.4, "channel": "r"}),
        ("wave", {"amplitude": 0.0125, "frequency": 3.0, "speed": 0.02}),
        ("pixelate", {"block": 3}),
        ("scanlines", {"period": 3, "thickness": 1, "darkness": 0.3, "offset": 2}),
    ],
    "crt_8bit": [
        ("dither", {"levels": 4, "block": 4}),
        ("scanlines", {"period": 2, "thickness": 1, "darkness": 0.3, "offset": 1}),
        ("bloom", {"threshold": 0.5, "sigma": 0.005, "strength": 0.4, "mode": "add"}),
    ],
    "vhs": [
        ("chroma_blur", {"sigma": 0.0125, "desat": 0.8}),
        # thin, small tracking-error bands (stands in for the notebook's tracking noise)
        ("glitch_slabs", {"count": 8, "min_shift": 0.002, "max_shift": 0.03,
                          "min_height": 0.004, "max_height": 0.02}),
    ],
    "vintage_film": [
        ("sepia", {}),
        ("grain", {"amount": 0.05, "size": 0.6}),
        ("vignette", {"strength": 0.45}),
        ("dust", {"count": 12}),
        ("flicker", {"amount": 0.03}),
    ],
    "hyperpop": [
        ("split_tone", {"shadow": (0, 217, 204), "highlight": (255, 26, 204), "strength": 0.45}),
        ("saturation", {"amount": 1.7}),
        ("sharpen", {"radius": 2.0, "amount": 2.5}),
        ("glitch_slabs", {"count": 5}),
        # strong lens fringe stands in for the notebook's RGB split
        ("chromatic_aberration", {"linear": 0.01, "quad": 0.03, "fringe_blur": 0.0}),
        ("scanlines", {"period": 3, "thickness": 1, "darkness": 0.25, "offset": 0}),
    ],
    "holographic": [
        # black -> dim cyan ramp at 0.8 strength == the notebook's 0.2*frame + 0.15*gray*cyan
        ("gradient_map", {"stops": ((0, 0, 0), (5, 43, 48)), "strength": 0.8}),
        ("edges", {"color": (26, 230, 255), "strength": 1.0, "blur": 1.0}),
        ("scanlines", {"period": 4, "thickness": 2, "darkness": 0.35, "speed": 2}),
        ("flicker", {"amount": 0.05, "dip_chance": 0.08, "dip_range": (0.4, 0.7)}),
    ],
    # the notebook flagged this one as "needs to be stronger" -- raise amounts when tuning
    "hdr_future": [
        ("sharpen", {"radius": 20.0, "amount": 1.0}),     # big radius = local contrast
        ("saturation", {"amount": 1.35}),
        ("split_tone", {"shadow": (80, 100, 160), "highlight": (255, 200, 140), "strength": 0.1}),
        ("bloom", {"threshold": 0.7, "sigma": 0.02, "strength": 0.6, "mode": "screen"}),
        ("sharpen", {"radius": 1.5, "amount": 1.0}),
    ],
    "glitch": [
        ("glitch_slabs", {"count": 6}),
        ("pixel_sort", {"bands": 5, "band_height": 10, "threshold": (0.45, 0.65)}),
    ],
}


_warned = set()


def _warn(name, e):
    if (name, type(e).__name__) not in _warned:
        _warned.add((name, type(e).__name__))
        print(f"[control_panel] filter {name!r} failed, skipping: {e!r}")


def _call(name, img, params):
    kw = dict(params or {})
    if name in _TIME_AWARE and "t" not in kw:
        kw["t"] = frame_t
    return FILTERS[name](img, **kw)


def apply_chain(img, pts, chain):
    """Run [(filter_name, params), ...] in order, in place, only inside polygon pts."""
    if not chain or pts is None or len(pts) < 3:
        return
    x, y, w, h = cv2.boundingRect(pts)
    roi = img[y:y + h, x:x + w]  # view into img
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts - np.array([x, y], np.int32)], 255)
    out = roi
    for name, params in chain:
        try:
            out = _call(name, out, params)
        except Exception as e:  # a bad param must never take down the video loop
            _warn(name, e)
    np.copyto(roi, out, where=(mask > 0)[..., None])


def apply_filter(img, pts, name=None, params=None):
    """Filter img in place, only inside polygon pts (Nx2 int32).
    name=None (or "custom") -> the live chain;  a filter name -> that one filter with params;
    a list of (name, params) -> that chain (this is what locked regions store)."""
    if name is None or name == "custom":
        steps = chain
    elif isinstance(name, (list, tuple)):
        steps = name
    elif name in FILTERS:
        steps = [(name, params)]
    else:
        return
    apply_chain(img, pts, steps)


def apply_preset(img, pts, preset):
    """Apply a PRESETS entry by name, in place, inside polygon pts."""
    apply_chain(img, pts, PRESETS.get(preset))


# --- setters ---
def set_tip(tip, on):
    if tip in enabled:
        enabled[tip] = on


def set_twist(on):
    global twist
    twist = on


def set_chain(items):
    """Replace the live chain with [[name, {params}], ...]. Raises ValueError/TypeError on bad input."""
    global chain, filter_name
    if len(items) > MAX_CHAIN:
        raise ValueError("chain too long")
    new = []
    for name, params in items:
        if name not in FILTERS or not isinstance(params, dict):
            raise ValueError(name)
        if not set(params) <= set(filter_defaults(name)):
            raise ValueError(f"unknown param for {name}")
        new.append((name, params))
    chain = new  # swap in one step so the render thread never sees a half-built chain
    filter_name = "custom" if new else "none"


def set_filter(name, params=None):
    """Single-filter shortcut (old /filter route): "none" clears the chain."""
    if name == "none":
        set_chain([])
    elif name in FILTERS:
        set_chain([(name, params or {})])
    else:
        raise ValueError(name)


# --- lock / undo / clear (voice commands) ---
def lock(pts=None):
    global flash_until
    pts = last_pts if pts is None else pts
    if not chain:
        return False, "pick a filter first"
    if pts is None or len(pts) < 3:
        return False, "no polygon visible"
    if len(locked) >= MAX_LOCKED:
        return False, f"limit of {MAX_LOCKED} regions reached"
    locked.append((pts.copy(), list(chain)))
    flash_until = time.time() + 0.4
    label = chain[0][0] if len(chain) == 1 else f"{len(chain)}-filter"
    return True, f"locked {label} region"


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
        elif u.path == "/chain":
            set_chain(json.loads(q["json"][0]))
        elif u.path == "/pinch":
            set_pinch(q["on"][0] == "1")
        else:
            return False
    except (KeyError, ValueError, TypeError):
        handler.send_error(400)
        return True
    handler.send_response(204)
    handler.end_headers()
    return True