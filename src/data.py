import argparse
import os
import urllib.request

import cv2
import numpy as np
from PIL import Image

kodak_url = "http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"


def download_kodak(folder):
    os.makedirs(folder, exist_ok=True)
    for i in range(1, 25):
        path = os.path.join(folder, "kodim{:02d}.png".format(i))
        if os.path.exists(path):
            continue
        print("downloading", path)
        with urllib.request.urlopen(kodak_url.format(i), timeout=60) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)


def list_images(folder):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))
    if not names:
        raise FileNotFoundError("no png files in " + folder)
    return names


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_dataset(folder, limit=None):
    names = list_images(folder)
    if limit:
        names = names[:limit]
    return [(n[:-4], load_image(os.path.join(folder, n))) for n in names]


def make_tuning_set(folder):
    import skimage.data as sd
    os.makedirs(folder, exist_ok=True)
    for name in ("astronaut", "coffee", "chelsea", "rocket"):
        path = os.path.join(folder, name + ".png")
        if not os.path.exists(path):
            Image.fromarray(getattr(sd, name)()).convert("RGB").save(path)


def make_synthetic(folder, count=4, size=(256, 384), seed=0):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, w = size
    for k in range(count):
        img = np.zeros((h, w, 3), np.float32)
        for sigma, amp in ((40, 0.5), (12, 0.25), (3, 0.08)):
            noise = rng.standard_normal((h, w, 3)).astype(np.float32)
            img += amp * cv2.GaussianBlur(noise, (0, 0), sigma) * (sigma ** 0.5)
        img = (img - img.min()) / (img.max() - img.min())
        img8 = np.ascontiguousarray((img * 255).astype(np.uint8))
        for _ in range(6):
            x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
            color = tuple(int(c) for c in rng.integers(0, 255, 3))
            if rng.random() < 0.5:
                cv2.rectangle(img8, (x, y), (x + 50, y + 40), color, -1)
            else:
                cv2.circle(img8, (x + 25, y + 25), 24, color, -1)
        cv2.putText(img8, "signal image video", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        Image.fromarray(img8).save(os.path.join(folder, "synthetic{:02d}.png".format(k + 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="download kodak or make synthetic test images")
    ap.add_argument("--folder", default="data/kodak")
    ap.add_argument("--synthetic", action="store_true", help="make synthetic images instead of downloading kodak")
    ap.add_argument("--tuning", action="store_true", help="make the tuning images (not kodak) in the folder")
    a = ap.parse_args()
    if a.tuning:
        make_tuning_set(a.folder)
    elif a.synthetic:
        make_synthetic(a.folder)
    else:
        download_kodak(a.folder)
    print("done:", len(list_images(a.folder)), "images in", a.folder)
