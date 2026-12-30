import json
import os
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

import codecs_classic
import deblock
import mini_jpeg

jpeg_qualities = [5, 10, 15, 20, 30, 40, 50, 60, 75, 90]
j2k_rates = [0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.75, 1.0, 1.5, 2.0]
mini_qualities = [5, 10, 15, 20, 30, 40, 50, 60, 75, 90]

deblock_params = (1.5, 0.6)
blur_sigma = 0.8


def load_deblock_params(path):
    global deblock_params, blur_sigma
    if os.path.exists(path):
        with open(path) as f:
            p = json.load(f)
        deblock_params = (p["c_alpha"], p["c_beta"])
        blur_sigma = p.get("blur_sigma", blur_sigma)
    return deblock_params, blur_sigma

_cache = {}


def mini_encode(img, q):
    key = (id(img), q)
    if key not in _cache:
        if len(_cache) > 40:
            _cache.clear()
        t0 = time.perf_counter()
        enc = mini_jpeg.encode(img, q)
        _cache[key] = (enc, time.perf_counter() - t0)
    return _cache[key]


def run_mini(img, q):
    enc, te = mini_encode(img, q)
    t0 = time.perf_counter()
    rec = mini_jpeg.reconstruct(enc)
    return rec, enc.bpp, te, time.perf_counter() - t0


def run_mini_deblock(img, q):
    enc, te = mini_encode(img, q)
    t0 = time.perf_counter()
    rec = mini_jpeg.reconstruct(enc, deblock_params=deblock_params)
    return rec, enc.bpp, te, time.perf_counter() - t0


def run_mini_blur(img, q):
    enc, te = mini_encode(img, q)
    t0 = time.perf_counter()
    rec = deblock.blur_image(mini_jpeg.reconstruct(enc), blur_sigma)
    return rec, enc.bpp, te, time.perf_counter() - t0


@dataclass
class Codec:
    name: str
    family: str
    points: list
    run: Callable


def build(with_learned=True):
    codecs = [
        Codec("jpeg", "classic", jpeg_qualities, codecs_classic.jpeg),
        Codec("jpeg2000", "classic", j2k_rates, codecs_classic.jpeg2000),
        Codec("mini_jpeg", "custom", mini_qualities, run_mini),
        Codec("mini_jpeg_deblock", "custom", mini_qualities, run_mini_deblock),
        Codec("mini_jpeg_blur", "custom", mini_qualities, run_mini_blur),
    ]
    if with_learned:
        import codecs_learned as cl
        for name, qs in cl.quality_ranges.items():
            codecs.append(Codec(name, "learned", list(qs), lambda img, q, n=name: cl.learned(img, n, q)))
    return codecs
