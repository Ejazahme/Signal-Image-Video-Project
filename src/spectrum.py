import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import crops
import data
import registry
from names import codec as show

bins = 32
rate_list = [0.25, 0.5]
codec_names = ("jpeg", "jpeg2000", "mini_jpeg", "mini_jpeg_deblock", "bmshj2018", "mbt2018", "cheng2020")


def luma(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def radial_power(a):
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f = np.fft.fftshift(np.fft.fft2((a - a.mean()) * win))
    p = np.abs(f) ** 2 / (win ** 2).sum()
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    r = np.hypot(*np.meshgrid(fx, fy))
    keep = r < 0.5
    idx = (r[keep] / 0.5 * bins).astype(int)
    return np.bincount(idx, weights=p[keep], minlength=bins) / np.maximum(np.bincount(idx, minlength=bins), 1)


def main():
    ap = argparse.ArgumentParser(description="radial power spectrum of the original, the reconstruction and the error")
    ap.add_argument("--data", default="data/kodak")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-learned", action="store_true")
    a = ap.parse_args()

    raw = pd.read_csv(os.path.join(a.out, "raw.csv"))
    registry.load_deblock_params(os.path.join(a.out, "tables", "deblock_params.json"))
    codecs = [c for c in registry.build(with_learned=not a.no_learned) if c.name in codec_names]
    images = data.load_dataset(a.data, a.limit)
    freq = (np.arange(bins) + 0.5) / bins * 0.5
    high = freq >= 0.25

    acc = {}
    for name, img in images:
        ref_p = radial_power(luma(img))
        for c in codecs:
            for r in rate_list:
                p = crops.pick_point(raw, name, c, r)
                if p is None:
                    continue
                rec, bpp, _, _ = c.run(img, p)
                rec = np.clip(rec, 0, 1)
                d = acc.setdefault((c.name, r), {"ref": [], "rec": [], "err": [], "bpp": []})
                d["ref"].append(ref_p)
                d["rec"].append(radial_power(luma(rec)))
                d["err"].append(radial_power(luma(rec) - luma(img)))
                d["bpp"].append(bpp)
        print(name, flush=True)

    rows = []
    fig, axes = plt.subplots(1, len(rate_list), figsize=(11, 4), sharey=True)
    for ax, r in zip(axes, rate_list):
        ref_mean = None
        for c in codecs:
            d = acc.get((c.name, r))
            if not d:
                continue
            ref = np.mean(d["ref"], axis=0)
            ref_mean = ref
            rec, err = np.mean(d["rec"], axis=0), np.mean(d["err"], axis=0)
            ax.plot(freq, 10 * np.log10(err + 1e-12), label=show(c.name), lw=1.3)
            rows.append({"codec": c.name, "target bpp": r, "mean bpp": float(np.mean(d["bpp"])),
                         "high-band power kept": float(rec[high].sum() / ref[high].sum()),
                         "share of error in high band": float(err[high].sum() / err.sum())})
        if ref_mean is not None:
            ax.plot(freq, 10 * np.log10(ref_mean + 1e-12), "k--", lw=1, label="original image")
        ax.set_title("about {} bpp".format(r))
        ax.set_xlabel("spatial frequency (cycles per pixel)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("power of the error (dB), luma")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    fig.savefig(os.path.join(a.out, "figures", "error_spectrum.png"), dpi=200)

    t = pd.DataFrame(rows).set_index(["codec", "target bpp"])
    t.to_csv(os.path.join(a.out, "tables", "spectrum.csv"))
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
