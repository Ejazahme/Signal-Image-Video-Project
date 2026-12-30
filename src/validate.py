import argparse
import os
import sys

import numpy as np
import pandas as pd

import registry

metric_cols = ["bpp", "psnr", "ssim", "msssim", "lpips", "blocking"]


def main():
    ap = argparse.ArgumentParser(description="validate results/raw.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.out, "raw.csv"))
    lines, failed = [], False

    def report(ok, text):
        nonlocal failed
        lines.append(("PASS  " if ok else "FAIL  ") + text)
        failed |= not ok

    has_learned = bool(set(df.codec) & {"bmshj2018", "mbt2018", "cheng2020"})
    expected = {c.name: [str(p) for p in c.points] for c in registry.build(with_learned=has_learned)}
    n_img = df.image.nunique()
    want = n_img * sum(len(v) for k, v in expected.items() if k in set(df.codec))
    report(len(df) == want and not df.duplicated(["image", "codec", "point"]).any(),
           "{} rows for {} images, expected {}, no duplicates".format(len(df), n_img, want))
    report(np.isfinite(df[metric_cols]).all().all(), "no missing or infinite values")
    report((df.bpp > 0).all() and df.psnr.between(10, 70).all(), "bpp positive, psnr between 10 and 70 dB")

    bad = []
    for (img, codec), g in df.groupby(["image", "codec"]):
        g = g.assign(p=g.point.astype(float)).sort_values("p")
        if (np.diff(g.bpp) < -1e-9).any() or (np.diff(g.psnr) < -0.1).any() or (np.diff(g.msssim) < -0.002).any():
            bad.append((img, codec))
    report(not bad, "bpp, psnr and ms-ssim rise with the quality setting for every image and codec" + ("" if not bad else ", exceptions: %s" % bad[:5]))

    m = df[df.codec == "mini_jpeg"].set_index(["image", "point"]).bpp
    same = all(np.allclose(m, df[df.codec == v].set_index(["image", "point"]).bpp.reindex(m.index)) for v in ("mini_jpeg_deblock", "mini_jpeg_blur") if v in set(df.codec))
    report(same, "deblocked and blurred decoders have the same bitrate as plain mini-jpeg (same bitstream)")

    j = df[df.codec == "jpeg"].set_index(["image", "point"]).bpp
    ratio = (m / j.reindex(m.index)).mean()
    report(0.85 < ratio < 1.15, "mini-jpeg bitrate is {:.3f} times the bitrate of Pillow JPEG at the same quality".format(ratio))

    if "jpeg2000" in set(df.codec):
        g = df[df.codec == "jpeg2000"]
        over = (g.bpp / g.point.astype(float) - 1).max()
        report(over < 0.1, "jpeg2000 real bitrate never above the target by more than {:.1f} percent".format(100 * max(over, 0)))

    for fam in ("bmshj2018", "mbt2018", "cheng2020"):
        if fam in set(df.codec):
            g = df[df.codec == fam].groupby("point").psnr.mean()
            report(True, "{}: mean psnr {:.1f} to {:.1f} dB over the quality range".format(fam, g.min(), g.max()))

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, "tables", "validation.txt"), "w") as f:
        f.write(text + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
