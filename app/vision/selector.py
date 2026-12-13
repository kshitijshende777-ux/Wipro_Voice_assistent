"""Turn-time context selection under the VLM's image/token budget.

Given the visual buffer, decide *which pixels* the model sees for this turn:

  1. "now"     - the newest usable frame, always, at full detail.
  2. "context" - keyframes from this turn's window that differ from "now",
                 packed into ONE labelled mosaic (2x2) so several moments cost
                 the tokens of a single image. Picked by greedy farthest-point
                 selection on thumbnails (diversity) with recency tie-break.
  3. "zoom"    - if the latest change is small and local (an object held up,
                 a hand gesture), a high-res crop of that region.

Images 2 and 3 are only added when the budget allows and they add information.
"""
from __future__ import annotations

import io
import threading
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from .buffer import Keyframe, VisualBuffer
from .features import FrameFeatures, change, hamming


@dataclass(frozen=True)
class VLMBudget:
    max_images: int = max(1, min(3, int(os.getenv("VLM_MAX_IMAGES", "2"))))  # configurable image budget
    tokens_per_image: int = 2048     # Groq counts a flat 2048 tokens per image
    now_long_side: int = 768
    mosaic_long_side: int = 768
    zoom_long_side: int = 512
    max_mosaic: int = 4
    jpeg_quality: int = 80


@dataclass(slots=True)
class ContextImage:
    role: str                 # "now" | "context" | "zoom"
    jpeg: bytes
    caption: str
    frame_ts: list[float]


@dataclass(slots=True)
class ContextPack:
    images: list[ContextImage] = field(default_factory=list)
    est_tokens: int = 0
    candidates: int = 0       # keyframes available in the window
    frames_in_window: int = 0 # raw frames received in the window (naive cost)
    build_ms: float = 0.0

    def prompt_text(self) -> str:
        return "\n".join(f"Image {i + 1} ({im.role}): {im.caption}" for i, im in enumerate(self.images))


_CACHE: dict = {}          # (kind, key) -> encoded JPEG; mosaics/zooms are reused across rebuilds
_CACHE_LOCK = threading.Lock()


def _cached(key, make):
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    data = make()
    with _CACHE_LOCK:
        while len(_CACHE) > 64:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = data
    return data


def _passthrough_or_encode(jpeg: bytes, long_side: int, q: int) -> bytes:
    """The client already sends small JPEGs: forward them untouched when they fit."""
    img = Image.open(io.BytesIO(jpeg))
    if max(img.size) <= long_side:
        return jpeg
    return _encode(img.convert("RGB"), long_side, q)


def _encode(img: Image.Image, long_side: int, q: int) -> bytes:
    img = img.copy()
    img.thumbnail((long_side, long_side), Image.LANCZOS)
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=q, optimize=False)
    return b.getvalue()


def _open(jpeg: bytes) -> Image.Image:
    return Image.open(io.BytesIO(jpeg)).convert("RGB")


def _region_name(bbox, w, h) -> str:
    cx, cy = (bbox[0] + bbox[2]) / 2 / w, (bbox[1] + bbox[3]) / 2 / h
    v = "top" if cy < 0.33 else "bottom" if cy > 0.66 else "middle"
    hz = "left" if cx < 0.33 else "right" if cx > 0.66 else "center"
    return f"{v}-{hz}"


def diverse_pick(frames: list[Keyframe], ref: FrameFeatures, k: int) -> list[Keyframe]:
    """Greedy farthest-point: each pick maximises its min distance to {now, picks}."""
    chosen: list[Keyframe] = []
    pool = list(frames)
    refs = [ref]
    while pool and len(chosen) < k:
        def dist(kf: Keyframe) -> float:
            return min(change(r, kf.feats)[0] for r in refs) + 1e-3 * kf.t  # recency tie-break
        best = max(pool, key=dist)
        if min(change(r, best.feats)[0] for r in refs) <= 0:
            break
        chosen.append(best); refs.append(best.feats); pool.remove(best)
    return sorted(chosen, key=lambda f: f.t)


def mosaic(frames: list[Keyframe], now_t: float, long_side: int) -> Image.Image:
    n = len(frames)
    cols = 1 if n == 1 else 2
    rows = (n + cols - 1) // cols
    tiles = [_open(f.jpeg) for f in frames]
    tw = long_side // cols
    th = int(tw * tiles[0].height / tiles[0].width)
    canvas = Image.new("RGB", (tw * cols, th * rows), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, (f, tile) in enumerate(zip(frames, tiles)):
        tile = tile.resize((tw, th), Image.BILINEAR)
        x, y = (i % cols) * tw, (i // cols) * th
        canvas.paste(tile, (x, y))
        label = f"#{i + 1}"
        draw.rectangle([x, y, x + 8 * len(label) + 8, y + 18], fill=(0, 0, 0))
        draw.text((x + 4, y + 3), label, fill=(255, 255, 0))
    return canvas


def _region_detail(f: FrameFeatures, bbox, ) -> float:
    """Local contrast inside bbox on the thumbnail (objects add structure)."""
    th, tw = f.thumb.shape
    x0, y0, x1, y1 = bbox
    sx, sy = tw / f.width, th / f.height
    r = f.thumb[int(y0 * sy):max(int(y0 * sy) + 1, int(y1 * sy)), int(x0 * sx):max(int(x0 * sx) + 1, int(x1 * sx))]
    return float(r.std())


def zoom_crop(buf: VisualBuffer, k: Keyframe, budget: VLMBudget) -> ContextImage | None:
    x0, y0, x1, y1 = k.bbox
    W, H = k.feats.width, k.feats.height
    area = (x1 - x0) * (y1 - y0) / (W * H)
    if not 0.02 < area < 0.35:
        return None
    # The change may be an appearance (object now visible in k) or a
    # disappearance (object was visible in the keyframe before k). Crop from
    # whichever shows more structure in that region.
    kfs = list(buf.keyframes)
    i = kfs.index(k)
    cands = [k] + ([kfs[i - 1]] if i > 0 else [])
    src_kf = max(cands, key=lambda c: _region_detail(c.feats, k.bbox))

    def make() -> bytes:
        src = _open(src_kf.jpeg)
        sx, sy = src.width / W, src.height / H
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw = max((x1 - x0) * 0.65, W * 0.15)   # pad 30%, at least 30% of the frame wide
        hh = max((y1 - y0) * 0.65, H * 0.15)
        crop = src.crop((max(0, (cx - hw) * sx), max(0, (cy - hh) * sy),
                         min(src.width, (cx + hw) * sx), min(src.height, (cy + hh) * sy)))
        return _encode(crop, budget.zoom_long_side, budget.jpeg_quality)

    data = _cached(("zoom", src_kf.t, k.bbox, budget.zoom_long_side), make)
    now_t = buf.latest[0] if buf.latest else src_kf.t
    return ContextImage("zoom", data,
                        f"close-up of the {_region_name(k.bbox, W, H)} region where something changed "
                        f"({src_kf.t - now_t:+.1f}s)", [src_kf.t])


def build_context(buf: VisualBuffer, window_start: float, now_t: float,
                  budget: VLMBudget = VLMBudget(), frames_in_window: int = 0) -> ContextPack:
    import time
    t0 = time.perf_counter()
    pack = ContextPack(frames_in_window=frames_in_window)
    if buf.latest is None:
        return pack
    lt, ljpeg, lf = buf.latest
    pack.images.append(ContextImage("now", _passthrough_or_encode(ljpeg, budget.now_long_side, budget.jpeg_quality),
                                    f"live camera view at the moment the user stopped speaking ({lt - now_t:+.1f}s)", [lt]))

    window = [k for k in buf.since(window_start) if k.t < lt - 0.05]
    pack.candidates = len(window)
    thr = buf.threshold
    informative = [k for k in window if change(lf, k.feats)[0] > thr or hamming(lf.dhash, k.feats.dhash) > 10]

    slots = budget.max_images - 1
    if informative and slots > 0:
        picks = diverse_pick(informative, lf, budget.max_mosaic)
        if picks:
            labels = ", ".join(f"#{i + 1} at {p.t - now_t:+.1f}s" for i, p in enumerate(picks))
            key = ("mosaic", tuple(p.t for p in picks), budget.mosaic_long_side)
            data = _cached(key, lambda: _encode(mosaic(picks, now_t, budget.mosaic_long_side),
                                                budget.mosaic_long_side, budget.jpeg_quality))
            pack.images.append(ContextImage(
                "context", data,
                f"{len(picks)} earlier moments from this turn, tiles numbered in time order ({labels} relative to now); "
                f"use them for anything that happened or changed while the user was talking", [p.t for p in picks]))
            slots -= 1

    # zoom on a small, recent local change (e.g. an object held up to the camera)
    recent = [k for k in buf.since(window_start) if k.bbox]
    if recent and slots > 0:
        z = zoom_crop(buf, recent[-1], budget)
        if z is not None:
            pack.images.append(z)
            slots -= 1

    pack.est_tokens = len(pack.images) * budget.tokens_per_image
    pack.build_ms = (time.perf_counter() - t0) * 1000
    return pack
