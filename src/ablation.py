import argparse
import os

import numpy as np
import pandas as pd

import data
import metrics
import mini_jpeg as mj

qualities = [10, 30, 50, 75]


def main():
    ap = argparse.ArgumentParser(description="ablations of the mini-jpeg")
    ap.add_argument("--data", default="data/kodak")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    rows = []
    for name, img in data.load_dataset(a.data, a.limit):
        for q in qualities:
            for sub in (True, False):
                enc = mj.encode(img, q, subsample=sub)
                rec = mj.reconstruct(enc)
                rows.append({"quality": q, "variant": "4:2:0" if sub else "4:4:4", "bpp": enc.bpp,
                             "psnr": metrics.psnr(img, rec), "ssim": metrics.ssim(img, rec),
                             "huffman / entropy bound": len(enc.payload) / enc.entropy_bytes})
        print(name, flush=True)
    t = pd.DataFrame(rows).groupby(["quality", "variant"]).mean()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    t.to_csv(os.path.join(a.out, "tables", "ablation.csv"))
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
