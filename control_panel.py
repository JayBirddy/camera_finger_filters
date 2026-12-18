import functools
import inspect
import json


from functools import lru_cache
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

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


def set_pinch(is_on):
    global pinch_enabled
    pinch_enabled = is_on


def note(success, msg):
    global event
    event = {"id": event["id"] + 1, "ok": success, "msg": msg}



#filters constants
SEPIA = np.array([[0.131, 0.534, 0.272],   # B' from (B, G, R)
                  [0.168, 0.686, 0.349],   # G'
                  [0.189, 0.769, 0.393]])  # R'

_BAYER4 = (1 / 16) * np.array([[0, 8, 2, 10],
                               [12, 4, 14, 6],
                               [3, 11, 1, 9],
                               [15, 7, 13, 5]], dtype=np.float32)


# Helpers:


def _f32(func):
    # Run func on a float32 [0,1] BGR image; convert back to uint8 afterwards.
    @functools.wraps(func)
    def wrapper(img, *args, **kwargs):
        float_image = img.astype(np.float32) / 255.0
        out = func(float_image, *args, **kwargs)
        return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return wrapper


def _luma(image):
    # BGR float -> (height, width) luma.
    return image[..., 0] * 0.114 + image[..., 1] * 0.587 + image[..., 2] * 0.299


def _bgr(rgb):
    return np.array(rgb[::-1], np.float32) / 255.0


def _row_shift(img, shifts):
    # Circularly shift each row of img by the matching entry in shifts, in pixels.
    height, width = img.shape[:2]
    cols = (np.arange(width)[None, :] - np.asarray(shifts)[:, None]) % width
    return img[np.arange(height)[:, None], cols]



def _warp(image, displacement_x, displacement_y, border=cv2.BORDER_REFLECT):
    # Sample image at (col + displacement_x, row + displacement_y).
    height, width = image.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    return cv2.remap(image,
                     grid_x + displacement_x.astype(np.float32),
                     grid_y + displacement_y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=border)


def _rint(rng, low, high):
    # rng.integers(low, high) that never errors on tiny ROIs.
    low = int(low)
    return int(rng.integers(low, max(low + 1, int(high))))


# Color Filters
def grayscale(img, strength=1.0):
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return gray if strength >= 1 else cv2.addWeighted(img, 1 - strength, gray, strength, 0)


def sepia(img, strength=1.0):
    sepia_image = cv2.transform(img, SEPIA)  # uint8 output saturates at 255
    return sepia_image if strength >= 1 else cv2.addWeighted(img, 1 - strength, sepia_image, strength, 0)


@lru_cache(maxsize=16)
def _gradient_lut(stops, positions):
    stops_bgr = np.array(stops, np.float32)[:, ::-1] / 255.0          # RGB -> BGR
    pos = np.linspace(0, 1, len(stops_bgr)) if positions is None else np.array(positions, np.float32)
    sample_positions = np.linspace(0, 1, 256)
    return np.stack([np.interp(sample_positions, pos, stops_bgr[:, channel_index])
                     for channel_index in range(3)], axis=1).astype(np.float32)


@_f32
def gradient_map(image, stops=((64, 13, 115), (255, 64, 179), (51, 242, 255)),
                 positions=None, strength=1.0):
    # Map brightness onto a color gradient. stops: RGB tuples dark->light; positions: 0-1 per stop.
    stops = tuple(tuple(stop) for stop in stops)
    positions = None if positions is None else tuple(positions)
    lut = _gradient_lut(stops, positions)
    mapped = lut[(np.clip(_luma(image), 0, 1) * 255).astype(np.uint8)]
    return image + (mapped - image) * strength


@_f32
def split_tone(image, shadow=(0, 217, 204), highlight=(255, 26, 204), strength=0.45, low=0.2, high=0.8):
    # Tint shadows one color and highlights another (smooth transition between low..high luma).
    luma = _luma(image)[..., None]
    blend = np.clip((luma - low) / max(high - low, 1e-6), 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    tone = _bgr(shadow) * (1 - blend) + _bgr(highlight) * blend
    return (1 - strength) * image + strength * tone * (0.4 + 1.2 * luma)




@_f32
def saturation(image, amount=1.5):
    # 1 = unchanged, 0 = gray, >1 = more vivid.
    gray = _luma(image)[..., None]
    return gray + (image - gray) * amount


# Resolution / Retro Filters 
@_f32
def pixelate(image, block=3):
    # Downscale by `block`, upscale with hard pixels.
    height, width = image.shape[:2]
    block = max(1, int(block))
    small = cv2.resize(image, (max(1, width // block), max(1, height // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)



@_f32
def dither(image, levels=4, block=4):
    # Downscale by `block`, ordered (Bayer) dither to `levels` per channel, upscale with hard pixels.
    height, width = image.shape[:2]
    block = max(1, int(block))
    small_width, small_height = max(1, width // block), max(1, height // block)
    small = cv2.resize(image, (small_width, small_height), interpolation=cv2.INTER_AREA)
    bayer = np.tile(_BAYER4, (small_height // 4 + 1, small_width // 4 + 1))[:small_height, :small_width, None]
    max_level = max(2, int(levels)) - 1
    quantized = np.clip(np.floor(small * max_level + bayer), 0, max_level) / max_level
    return cv2.resize(quantized, (width, height), interpolation=cv2.INTER_NEAREST)


@_f32
def scanlines(image, period=3, thickness=1, darkness=0.3, offset=0, speed=0.0, frame_number=0):
    # Darken `thickness` rows out of every `period`. speed = rows/frame the bands crawl downward.
    row_indices = np.arange(image.shape[0])
    mask = ((row_indices + int(speed * frame_number) - offset) % max(1, int(period))) < thickness
    out = image.copy()
    out[mask] *= 1 - darkness
    return out


@_f32
def vignette(image, strength=0.45):
    height, width = image.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    radius_squared = ((grid_x - width / 2) / (width / 2)) ** 2 + ((grid_y - height / 2) / (height / 2)) ** 2
    return image * (1 - strength * np.clip(radius_squared / 2, 0, 1))[..., None]


# blur/sharpen/glow 
@_f32
def sharpen(image, radius=2.0, amount=1.0):
    # Unsharp mask. radius = blur sigma in px.
    return image + amount * (image - cv2.GaussianBlur(image, (0, 0), max(radius, 1e-3)))


@_f32
def bloom(image, threshold=0.7, sigma=0.02, strength=0.6, mode="screen"):
    # Blur the bright parts and blend them back. sigma is frac of width; mode 'screen' or 'add'.
    width = image.shape[1]
    bright = np.clip(image - threshold, 0, None) / max(1 - threshold, 1e-6)
    glow = cv2.GaussianBlur(bright, (0, 0), max(1.0, sigma * width))
    if mode == "add":
        return image + strength * glow
    return 1 - (1 - image) * (1 - strength * np.clip(glow, 0, 1))


@_f32
def chroma_blur(image, sigma=0.0125, desat=0.8):
    # VHS-style horizontal color smear: blur chroma only, luma stays sharp. sigma is frac of width.
    width = image.shape[1]
    sigma_px = max(2.0, sigma * width)
    kernel_width = int(sigma_px * 6) | 1
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    for channel_index in (1, 2):
        blurred = cv2.GaussianBlur(ycc[..., channel_index], (kernel_width, 1), sigma_px)
        ycc[..., channel_index] = 0.5 + (blurred - 0.5) * desat
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


@_f32
def edges(image, color=(26, 230, 255), strength=1.0, blur=1.0):
    # Add glowing colored edges (Sobel, normalised so strong edges hit ~1).
    blurred_luma = cv2.GaussianBlur(_luma(image), (0, 0), max(blur, 1e-3))
    edge_magnitude = np.hypot(cv2.Sobel(blurred_luma, cv2.CV_32F, 1, 0),
                              cv2.Sobel(blurred_luma, cv2.CV_32F, 0, 1))
    edge_magnitude = np.clip(edge_magnitude / (np.percentile(edge_magnitude, 99) + 1e-6), 0, 1)
    return image + strength * edge_magnitude[..., None] * _bgr(color)


# grain / noise / film
@_f32
def grain(image, amount=0.05, size=0.6, seed=0, frame_number=0):
    # Film grain. amount = noise std, size = blur sigma of the noise in px (bigger = coarser).
    rng = np.random.default_rng((seed, frame_number))
    noise = rng.normal(0, amount, image.shape[:2]).astype(np.float32)
    if size > 0:
        noise = cv2.GaussianBlur(noise, (0, 0), size)
    return image + noise[..., None]


@_f32
def dust(image, count=12, opacity=(0.15, 0.35), size=2, seed=0, frame_number=0):
    # Random dark/light specks. count is the average number per frame.
    height, width = image.shape[:2]
    rng = np.random.default_rng((seed, frame_number))
    out = image.copy()
    for _ in range(rng.poisson(count)):
        speck_x, speck_y = _rint(rng, 0, width), _rint(rng, 0, height)
        speck_size = _rint(rng, 1, size + 1)
        speck_opacity = rng.uniform(*opacity)
        tone = 0.05 if rng.random() < 0.5 else 0.95
        speck_region = out[speck_y:speck_y + speck_size, speck_x:speck_x + speck_size]
        out[speck_y:speck_y + speck_size, speck_x:speck_x + speck_size] = (
            (1 - speck_opacity) * speck_region + speck_opacity * tone)
    return out


@_f32
def flicker(image, amount=0.03, dip_chance=0.0, dip_range=(0.4, 0.7), seed=0, frame_number=0):
    # Per-frame brightness jitter, plus occasional hard dips (dip_chance per frame).
    rng = np.random.default_rng((seed, frame_number))
    gain = 1 + rng.normal(0, amount)
    if rng.random() < dip_chance:
        gain *= rng.uniform(*dip_range)
    return image * gain


#channel / lens
@_f32
def ghost(image, shift=0.025, mix=0.4, channel="r"):
    # Blend a horizontally shifted copy of one channel ('r','g','b') back in. shift is frac of width.
    channel_index = {"b": 0, "g": 1, "r": 2}[channel]
    out = image.copy()
    moved = np.roll(image[..., channel_index], int(round(shift * image.shape[1])), axis=1)
    out[..., channel_index] = (1 - mix) * image[..., channel_index] + mix * moved
    return out


@lru_cache(maxsize=4)
def _ca_maps(height, width, linear, quad):
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    center_y, center_x = (height - 1) / 2, (width - 1) / 2
    offset_y, offset_x = grid_y - center_y, grid_x - center_x
    radius_squared = (offset_x ** 2 + offset_y ** 2) / (center_x ** 2 + center_y ** 2 + 1e-6)
    out = []
    for sign in (+1, -1):                      # red grows, blue shrinks
        scale = 1 + sign * (linear + quad * radius_squared)
        out.append(((center_x + offset_x * scale).astype(np.float32),
                    (center_y + offset_y * scale).astype(np.float32)))
    return out, (np.clip(radius_squared, 0, 1) ** 1.5).astype(np.float32)


@_f32
def chromatic_aberration(image, linear=0.002, quad=0.012, fringe_blur=1.5):
    # Lens fringing: red/blue magnified differently, growing toward the edges.
    height, width = image.shape[:2]
    (red_map, blue_map), wgt = _ca_maps(height, width, float(linear), float(quad))
    out = image.copy()
    for channel_index, (map_x, map_y) in ((2, red_map), (0, blue_map)):
        channel_image = cv2.remap(image[..., channel_index], map_x, map_y,
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if fringe_blur > 0:
            channel_image = channel_image * (1 - wgt) + cv2.GaussianBlur(channel_image, (0, 0), fringe_blur) * wgt
        out[..., channel_index] = channel_image
    return out


# warps
@_f32
def wave(image, amplitude=0.0125, frequency=3.0, speed=0.02, frame_number=0):
    # Horizontal sine row-shift. amplitude is frac of width, frequency = cycles per frame height,
    # speed = cycles/frame of drift.
    height, width = image.shape[:2]
    row_indices = np.arange(height)
    shifts = np.round(amplitude * width * np.sin(
        2 * np.pi * (frequency * row_indices / height + speed * frame_number))).astype(int)
    return _row_shift(image, shifts)


@lru_cache(maxsize=8)
def _drops(drop_count, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(drop_count):
        tau = rng.uniform(25, 50)
        # (center_x, center_y, phase, period, tau, speed, wavelength, amplitude)   spatial values are frac of width
        out.append((rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 4 * tau), 4 * tau, tau,
                    rng.uniform(0.006, 0.012), rng.uniform(0.03, 0.25), rng.uniform(0.006, 0.14)))
    return out


@_f32
def ripples(image, drops=12, amplitude=1.0, speed=1.0, wobble=0.004, seed=0, frame_number=0):
    # Water-drop ripples plus a gentle whole-frame wobble (wobble = frac of width, 0 = off).
    # Drops respawn on a loop, so it is stateless: same (seed, frame_number) -> same frame.
    #
    # Uses Backward Mapping: for each pixel in the output, figure out where it came from in the input.
    # This avoids holes in the image and is more efficient than Forward Mapping, which would require
    # scattering pixels to new locations.
    height, width = image.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    displacement_x = np.zeros((height, width), np.float32)
    displacement_y = np.zeros((height, width), np.float32)
    for center_x, center_y, phase, period, tau, spd, wavelength, amp in _drops(int(drops), int(seed)):
        # how long its been since this drop started its current cycle (0..period)
        age = (frame_number + phase) % period
        #convert from frac-of-width to px coordinates
        center_x, center_y = center_x * width, center_y * height
        # calculate distance from the drop center in pixels
        radius = np.hypot(grid_x - center_x, grid_y - center_y)
        # distance from the drop's current wavefront (px)
        front_distance = radius - spd * width * speed * age
        # wavelength in px
        wlp = wavelength * width
        # magnitude of the ripple at this pixel (px/frame)
        mag = (amplitude * amp * width * np.exp(-age / tau)
               * np.exp(-(front_distance / (1.5 * wlp)) ** 2) * np.sin(2 * np.pi * front_distance / wlp))
        # avoid divide-by-zero at the drop center
        radius = np.maximum(radius, 1e-3)
        # compute the displacement vector for this pixel and add it to the total
        displacement_x += mag * (grid_x - center_x) / radius
        displacement_y += mag * (grid_y - center_y) / radius
    #plug into backward mapping helper function
    return _warp(image, displacement_x, displacement_y)


# Random glitch
@_f32
def glitch_slabs(image, count=5, min_shift=0.03, max_shift=0.15, min_height=0.025, max_height=0.125,
                 seed=0, frame_number=0):
    # Horizontal slabs of rows thrown sideways; re-rolled every 2 frames. Sizes are frac of frame.
    height, width = image.shape[:2]
    rng = np.random.default_rng((seed, frame_number // 2))
    shifts = np.zeros(height, dtype=int)
    #iterates over a random number of slabs, between 2 and count (inclusive)
    for _ in range(_rint(rng, min(2, count), count + 1)):
        #calculate the top row and height of the slab, ensuring it fits within the image
        top = _rint(rng, 0, height)
        #calculate the height of the slab, ensuring it fits within image and is at least 1 pixel tall
        slab_height = _rint(rng, max(1, height * min_height), height * max_height)
        #calculate the horizontal shift for the slab randomly
        shifts[top:top + slab_height] = int(rng.choice([-1, 1]) * rng.uniform(min_shift, max_shift) * width)
    #plug into shifting helper function
    return _row_shift(image, shifts)


@_f32
def pixel_sort(image, bands=5, band_height=10, threshold=(0.45, 0.65), seed=0, frame_number=0):
    # Sort runs of bright pixels by brightness inside a few random bands of rows.
    # Similar to glitch effect, but brightness-based to immitate vhs
    height, width = image.shape[:2]
    rng = np.random.default_rng((seed, frame_number))
    out = image.copy()
    luma = _luma(image)
    thr = rng.uniform(*threshold)
    for _ in range(_rint(rng, min(2, bands), bands + 1)):
        top = _rint(rng, 0, height)
        band = _rint(rng, 2, band_height)
        desc = rng.random() < 0.5
        for row in range(top, min(height, top + band)):
            bright_mask = luma[row] > thr
            transitions = np.diff(np.concatenate(([0], bright_mask.astype(np.int8), [0])))
            for run_start, run_end in zip(np.where(transitions == 1)[0], np.where(transitions == -1)[0]):
                if run_end - run_start < 3:
                    continue
                order = np.argsort(luma[row, run_start:run_end])
                out[row, run_start:run_end] = out[row, run_start:run_end][order[::-1] if desc else order]
    return out


from scipy.spatial import cKDTree 

@lru_cache(maxsize=4)
def _cells(height, width, cell_count, seed):
    # helper for mosaic filter: generate cell_count random Voronoi cells in a height x width image, return labels and counts.
    rng = np.random.default_rng(seed)
    seeds = np.column_stack([rng.uniform(0, height, cell_count), rng.uniform(0, width, cell_count)])
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    labels = cKDTree(seeds).query(np.column_stack([grid_y.ravel(), grid_x.ravel()]))[1]
    return labels, np.maximum(np.bincount(labels, minlength=cell_count), 1)


@_f32
def mosaic(image, cell_area=1000, seed=0, strength=1.0):
    # Stained-glass: random Voronoi cells filled with their average color. cell_area = px^2 per cell.
    height, width = image.shape[:2]
    cell_count = max(1, height * width // max(1, int(cell_area)))
    labels, counts = _cells(height, width, cell_count, int(seed))
    flat = image.reshape(-1, 3)
    #means is an array of shape (cell_count, 3) where each row corresponds to the average color of a Voronoi cell.
    means = np.stack([np.bincount(labels, weights=flat[:, channel_index], minlength=cell_count) / counts
                      for channel_index in range(3)], axis=1)
    #return the original image blended with the mosaic effect based on the strength parameter.
    return image + (means[labels].reshape(height, width, 3).astype(np.float32) - image) * strength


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

# filters whose signature has a `frame_number` param get frame_t injected automatically
_TIME_AWARE = {name for name, filter_function in FILTERS.items()
               if "frame_number" in inspect.signature(filter_function).parameters}


def filter_defaults(name):
    # {param: default} for a filter, handy for building UI sliders / presets.
    return {param_name: param.default
            for param_name, param in inspect.signature(FILTERS[name]).parameters.items()
            if param_name not in ("img", "image", "frame_number")
            and param.default is not inspect.Parameter.empty}


#presets: the high-level looks, expressed as ordered chains of low-level filters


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


def _warn(name, error):
    if (name, type(error).__name__) not in _warned:
        _warned.add((name, type(error).__name__))
        print(f"[control_panel] filter {name!r} failed, skipping: {error!r}")


def _call(name, img, params):
    kwargs = dict(params or {})
    if name in _TIME_AWARE and "frame_number" not in kwargs:
        kwargs["frame_number"] = frame_t
    return FILTERS[name](img, **kwargs)


def apply_chain(img, pts, chain):
    # Run [(filter_name, params), ...] in order, in place, only inside polygon pts.
    if not chain or pts is None or len(pts) < 3:
        return
    box_x, box_y, box_width, box_height = cv2.boundingRect(pts)
    roi = img[box_y:box_y + box_height, box_x:box_x + box_width]  # view into img
    roi_height, roi_width = roi.shape[:2]
    if roi_height == 0 or roi_width == 0:
        return
    mask = np.zeros((roi_height, roi_width), np.uint8)
    cv2.fillPoly(mask, [pts - np.array([box_x, box_y], np.int32)], 255)
    out = roi
    for name, params in chain:
        try:
            out = _call(name, out, params)
        except Exception as error:  # a bad param must never take down the video loop
            _warn(name, error)
    np.copyto(roi, out, where=(mask > 0)[..., None])


def apply_filter(img, pts, name=None, params=None):
    """ Filter img in place, only inside polygon pts (Nx2 int32).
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
    """ Apply a PRESETS entry by name, in place, inside polygon pts. """
    apply_chain(img, pts, PRESETS.get(preset))


# --- setters ---
def set_tip(tip, is_on):
    if tip in enabled:
        enabled[tip] = is_on


def set_twist(is_on):
    global twist
    twist = is_on


def set_chain(items):
    # Replace the live chain with [[name, {params}], ...]. Raises ValueError/TypeError on bad input.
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
    # Single-filter shortcut (old /filter route): "none" clears the chain.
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
    # Handle control-panel routes. Returns True if the request was handled.
    parsed_url = urlparse(handler.path)
    query_params = parse_qs(parsed_url.query)

    if parsed_url.path in JSON_ROUTES:
        success, msg = JSON_ROUTES[parsed_url.path]()
        body = json.dumps({"ok": success, "msg": msg, "count": len(locked)}).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        return True

    try:
        if parsed_url.path == "/twist":
            set_twist(query_params["on"][0] == "1")
        elif parsed_url.path == "/set":
            set_tip(int(query_params["tip"][0]), query_params["on"][0] == "1")
        elif parsed_url.path == "/filter":
            set_filter(query_params["name"][0])
        elif parsed_url.path == "/chain":
            set_chain(json.loads(query_params["json"][0]))
        elif parsed_url.path == "/pinch":
            set_pinch(query_params["on"][0] == "1")
        else:
            return False
    except (KeyError, ValueError, TypeError):
        handler.send_error(400)
        return True
    handler.send_response(204)
    handler.end_headers()
    return True