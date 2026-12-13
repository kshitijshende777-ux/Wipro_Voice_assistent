"""Cheap per-frame features, computed on a tiny decode of the JPEG.

PIL's `draft()` asks libjpeg to decode at 1/2, 1/4 or 1/8 scale straight from
the DCT coefficients, so a 640x480 frame is analysed at 80x60 for well under a
millisecond. Only frames that are *kept* are ever fully decoded.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

THUMB = (64, 48)
GRID = (8, 6)  # change map resolution (columns, rows)
TOPK = 3


@dataclass(slots=True)
class FrameFeatures:
    thumb: np.ndarray        # float32 gray, THUMB[::-1] shape, 0..1
    dhash: int               # 64-bit difference hash (structure)
    sharpness: float         # variance of Laplacian on the thumbnail
    brightness: float        # mean luma 0..1
    width: int
    height: int


def decode_small(jpeg: bytes) -> tuple[Image.Image, tuple[int, int]]:
    img = Image.open(io.BytesIO(jpeg))
    size = img.size
    img.draft("L", (THUMB[0] * 2, THUMB[1] * 2))
    return img.convert("L"), size


def _dhash(gray: Image.Image) -> int:
    a = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _laplacian_var(a: np.ndarray) -> float:
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def extract(jpeg: bytes) -> FrameFeatures:
    gray, (w, h) = decode_small(jpeg)
    sharp_src = np.asarray(gray, dtype=np.float32) / 255.0      # ~128x96: enough detail for blur
    thumb = np.asarray(gray.resize(THUMB, Image.BILINEAR), dtype=np.float32) / 255.0
    return FrameFeatures(thumb=thumb, dhash=_dhash(gray), sharpness=_laplacian_var(sharp_src),
                         brightness=float(thumb.mean()), width=w, height=h)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def change(a: FrameFeatures, b: FrameFeatures) -> tuple[float, np.ndarray]:
    """Global change score and a coarse per-cell change map.

    Brightness is normalised first so auto-exposure / lighting drift alone does
    not look like new content.
    """
    # gain normalisation: dimming/exposure scales luma multiplicatively
    ta = a.thumb * (0.5 / (a.brightness + 1e-3))
    tb = b.thumb * (0.5 / (b.brightness + 1e-3))
    d = np.abs(ta - tb)
    gh, gw = GRID[1], GRID[0]
    cells = d.reshape(gh, d.shape[0] // gh, gw, d.shape[1] // gw).mean(axis=(1, 3))
    # Score = mean of the top TOPK cells (~6% of the frame): sensitive to a
    # *local* change (a hand, an object held up) that a global mean would dilute.
    k = TOPK
    score = float(np.sort(cells.ravel())[-k:].mean())
    return score, cells


def changed_bbox(cells: np.ndarray, thr: float, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(cells > thr)
    if len(xs) == 0:
        return None
    w, h = size
    cw, ch = w / cells.shape[1], h / cells.shape[0]
    return (int(xs.min() * cw), int(ys.min() * ch), int((xs.max() + 1) * cw), int((ys.max() + 1) * ch))
