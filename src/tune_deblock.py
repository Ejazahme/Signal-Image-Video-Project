import argparse
import itertools
import json
import os

import numpy as np

import data
import deblock
import metrics
import mini_jpeg as mj

grid_alpha = [0.5, 1.0, 1.5, 2.0, 3.0]
grid_beta = [0.2, 0.4, 0.6, 1.0, 1.5]
sigmas = [0.4, 0.6, 0.8, 1.0, 1.4]
qualities = [10, 20, 30, 50]


def save_grid(grid, csv_path, fig_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    pd.DataFrame(grid, index=["alpha %.1f" % v for v in grid_alpha], columns=["beta %.1f" % v for v in grid_beta]).to_csv(csv_path)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    im = ax.imshow(grid, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(grid_beta)))
    ax.set_xticklabels(grid_beta)
    ax.set_yticks(range(len(grid_alpha)))
    ax.set_yticklabels(grid_alpha)
    ax.set_xlabel("beta (times the quantization step)")
    ax.set_ylabel("alpha (times the quantization step)")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, "%.2f" % grid[i, j], ha="center", va="center", color="w", fontsize=7)
    fig.colorbar(im, label="mean psnr gain (dB)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="tune deblocking thresholds and the blur sigma on psnr")
    ap.add_argument("--data", default="data/tuning", help="images used for tuning, must not be test images")
    ap.add_argument("--out", default="results")
    ap.add_argument("--images", default="astronaut,coffee,chelsea,rocket", help="comma separated names")
    a = ap.parse_args()

    if a.data == "data/tuning":
        data.make_tuning_set(a.data)
    names = a.images.split(",")
    imgs = [(n, im) for n, im in data.load_dataset(a.data) if n in names] or data.load_dataset(a.data, 2)
    encs = [(im, mj.encode(im, q)) for _, im in imgs for q in qualities]
    base = np.mean([metrics.psnr(im, mj.reconstruct(e)) for im, e in encs])

    best = None
    grid = np.zeros((len(grid_alpha), len(grid_beta)))
    for (i, ca), (j, cb) in itertools.product(enumerate(grid_alpha), enumerate(grid_beta)):
        p = np.mean([metrics.psnr(im, mj.reconstruct(e, deblock_params=(ca, cb))) for im, e in encs])
        grid[i, j] = p - base
        print("alpha {:.1f} beta {:.1f}  mean psnr gain {:+.3f} dB".format(ca, cb, p - base))
        if best is None or p > best[0]:
            best = (p, ca, cb)
    bs = max(sigmas, key=lambda s: np.mean([metrics.psnr(im, deblock.blur_image(mj.reconstruct(e), s)) for im, e in encs]))
    out = {"c_alpha": best[1], "c_beta": best[2], "blur_sigma": bs,
           "tuned_on": [n for n, _ in imgs], "psnr_gain_db": float(best[0] - base),
           "note": "tuned on psnr with images that are not in the test set"}
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    save_grid(grid, os.path.join(a.out, "tables", "deblock_grid.csv"), os.path.join(a.out, "figures", "deblock_sensitivity.png"))
    with open(os.path.join(a.out, "tables", "deblock_params.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("chosen:", out)


if __name__ == "__main__":
    main()
