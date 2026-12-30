import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data
import metrics
import registry
from names import codec as show


def pick_point(raw, name, codec, target):
    g = raw[(raw.image == name) & (raw.codec == codec.name)]
    if g.empty:
        return None
    p = g.iloc[(g.bpp - target).abs().argmin()]["point"]
    return type(codec.points[0])(float(p))


def crop_slice(img, size, cx, cy):
    h, w = img.shape[:2]
    y0 = int(np.clip(cy * h - size // 2, 0, h - size))
    x0 = int(np.clip(cx * w - size // 2, 0, w - size))
    return (slice(y0, y0 + size), slice(x0, x0 + size))


def caption(name, bpp, ref, rec):
    return "{}\n{:.2f} bpp  {:.1f} dB\nLPIPS {:.3f}".format(name, bpp, metrics.psnr(ref, rec), metrics.lpips_distance(ref, rec))


def figure_codecs(raw, imgs, names, codecs, a, path):
    fig, axes = plt.subplots(len(names), len(codecs) + 1, figsize=(2.3 * (len(codecs) + 1), 2.9 * len(names)))
    axes = np.atleast_2d(axes)
    for r, n in enumerate(names):
        img = imgs[n]
        sl = crop_slice(img, a.size, a.cx, a.cy)
        axes[r, 0].imshow(img[sl])
        axes[r, 0].set_title(n + "\noriginal", fontsize=7)
        for k, c in enumerate(codecs):
            p = pick_point(raw, n, c, a.bpp)
            if p is None:
                axes[r, k + 1].axis("off")
                continue
            rec, bpp, _, _ = c.run(img, p)
            rec = np.clip(rec, 0, 1)
            axes[r, k + 1].imshow(rec[sl])
            axes[r, k + 1].set_title(caption(show(c.name), bpp, img, rec), fontsize=7)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_deblock(imgs, names, a, path):
    import mini_jpeg as mj
    import deblock
    fig, axes = plt.subplots(len(names), 4, figsize=(9.2, 2.9 * len(names)))
    axes = np.atleast_2d(axes)
    for r, n in enumerate(names):
        img = imgs[n]
        sl = crop_slice(img, a.size, a.cx, a.cy)
        enc = mj.encode(img, a.deblock_quality)
        variants = [("original", img),
                    ("mini-JPEG", mj.reconstruct(enc)),
                    ("deblocked", mj.reconstruct(enc, deblock_params=registry.deblock_params)),
                    ("global blur", deblock.blur_image(mj.reconstruct(enc), registry.blur_sigma))]
        for k, (title, rec) in enumerate(variants):
            axes[r, k].imshow(np.clip(rec, 0, 1)[sl])
            if k == 0:
                axes[r, k].set_title("{}\n{}".format(n, title), fontsize=7)
            else:
                axes[r, k].set_title("{}  q{}\n{:.2f} bpp  {:.1f} dB\nblocking {:+.3f}".format(
                    title, a.deblock_quality, enc.bpp, metrics.psnr(img, np.clip(rec, 0, 1)),
                    metrics.blocking(img, np.clip(rec, 0, 1))), fontsize=7)
            axes[r, k].set_xticks([])
            axes[r, k].set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="crops of the reconstructions at a target bitrate")
    ap.add_argument("--data", default="data/kodak")
    ap.add_argument("--out", default="results")
    ap.add_argument("--images", default="kodim04,kodim07,kodim13,kodim23")
    ap.add_argument("--bpp", type=float, default=0.25)
    ap.add_argument("--size", type=int, default=128, help="crop side in pixels")
    ap.add_argument("--cx", type=float, default=0.5, help="crop centre, fraction of the width")
    ap.add_argument("--cy", type=float, default=0.5, help="crop centre, fraction of the height")
    ap.add_argument("--deblock-quality", type=int, default=10)
    ap.add_argument("--no-learned", action="store_true")
    a = ap.parse_args()

    raw = pd.read_csv(os.path.join(a.out, "raw.csv"))
    registry.load_deblock_params(os.path.join(a.out, "tables", "deblock_params.json"))
    wanted = ("jpeg", "jpeg2000", "mini_jpeg", "mini_jpeg_deblock", "bmshj2018", "mbt2018", "cheng2020")
    codecs = [c for c in registry.build(with_learned=not a.no_learned) if c.name in wanted]
    imgs = dict(data.load_dataset(a.data))
    names = [n for n in a.images.split(",") if n in imgs] or list(imgs)[:2]
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)

    p1 = os.path.join(a.out, "figures", "crops_{}bpp.png".format(a.bpp))
    figure_codecs(raw, imgs, names, codecs, a, p1)
    p2 = os.path.join(a.out, "figures", "crops_deblock.png")
    figure_deblock(imgs, names, a, p2)
    print("saved", p1, p2)


if __name__ == "__main__":
    main()
