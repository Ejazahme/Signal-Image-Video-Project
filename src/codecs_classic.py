import io
import time

import numpy as np
from PIL import Image


def to_uint8(x):
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def roundtrip(img, fmt, **kwargs):
    h, w = img.shape[:2]
    buf = io.BytesIO()
    t0 = time.perf_counter()
    Image.fromarray(to_uint8(img)).save(buf, fmt, **kwargs)
    t1 = time.perf_counter()
    data = buf.getvalue()
    rec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float32) / 255.0
    t2 = time.perf_counter()
    return rec, len(data) * 8.0 / (h * w), t1 - t0, t2 - t1


def jpeg(img, quality):
    return roundtrip(img, "JPEG", quality=int(quality), optimize=True)


def jpeg2000(img, target_bpp):
    ratio = 24.0 / float(target_bpp)
    return roundtrip(img, "JPEG2000", quality_mode="rates", quality_layers=[ratio], irreversible=True, mct=1)
