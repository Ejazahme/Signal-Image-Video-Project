import argparse
import csv
import os
import time

import numpy as np
import pandas as pd

codecs_used = ("jpeg", "jpeg2000", "mini_jpeg", "mini_jpeg_deblock", "bmshj2018", "mbt2018", "cheng2020")
_net = None


def lpips_vgg(x, y):
    import lpips
    import torch
    import metrics
    global _net
    if _net is None:
        _net = metrics.load_lpips(lpips, torch, net_name="vgg")
    with torch.no_grad():
        return float(_net(metrics.to_tensor(x) * 2 - 1, metrics.to_tensor(y) * 2 - 1).item())


def compute(data_dir, out_dir, limit=None):
    import data
    import registry
    path = os.path.join(out_dir, "raw_vgg.csv")
    registry.load_deblock_params(os.path.join(out_dir, "tables", "deblock_params.json"))
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r["image"], r["codec"], r["point"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(path)
    codecs = [c for c in registry.build(with_learned=True) if c.name in codecs_used]
    images = data.load_dataset(data_dir, limit)
    t0 = time.time()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "codec", "point", "bpp", "lpips_vgg"])
        if new_file:
            w.writeheader()
        for name, img in images:
            for c in codecs:
                for p in c.points:
                    if (name, c.name, str(p)) in done:
                        continue
                    rec, bpp, _, _ = c.run(img, p)
                    w.writerow({"image": name, "codec": c.name, "point": p, "bpp": bpp,
                                "lpips_vgg": lpips_vgg(img, np.clip(rec, 0, 1))})
                f.flush()
            print("{}  {:.0f}s".format(name, time.time() - t0), flush=True)
    print("finished, results in", path)


def report(df, out_dir):
    path = os.path.join(out_dir, "raw_vgg.csv")
    if not os.path.exists(path):
        print("\nrobustness: results/raw_vgg.csv not found, run src/robustness.py to add the lpips-vgg check")
        return
    import analysis as an
    v = pd.read_csv(path)
    m = df.merge(v[["image", "codec", "point", "bpp", "lpips_vgg"]], on=["image", "codec", "point"], suffixes=("", "_v"))
    lines = ["robustness check: lpips with vgg backbone (rows matched: %d)" % len(m),
             "largest bitrate difference between the two runs: %.2e bpp" % float((m.bpp - m.bpp_v).abs().max())]
    lines.append("rank correlation of lpips-alex and lpips-vgg over all rows (spearman): %.3f"
                 % m[["lpips", "lpips_vgg"]].corr(method="spearman").iloc[0, 1])

    rows = []
    for name in ("cheng2020", "mbt2018", "bmshj2018", "jpeg2000", "mini_jpeg"):
        if name in set(m.codec):
            r = {"codec": name}
            for metric in ("psnr", "lpips", "lpips_vgg"):
                r[metric], r[metric + " ci low"], r[metric + " ci high"] = an.boot_mean(an.bd_per_image(m, "jpeg", name, metric))
            rows.append(r)
    bd = pd.DataFrame(rows).set_index("codec")
    bd.to_csv(os.path.join(out_dir, "tables", "robustness_bd.csv"))
    lines.append("bd-rate vs jpeg (%), psnr / lpips-alex / lpips-vgg\n" + bd[["psnr", "lpips", "lpips_vgg"]].round(1).to_string())

    m2 = m.copy()
    m2["lpips"] = m2["lpips_vgg"]
    cond = an.conditions(m2)
    imgs = np.array(sorted(cond.image.unique()))
    conc, n = an.concordance(cond, "psnr", "lpips", imgs)
    lines.append("agreement psnr vs lpips-vgg by pair type: " + ", ".join("%s %.3f (%d pairs)" % (k, conc[k], n[k]) for k in conc))

    if {"mini_jpeg", "mini_jpeg_deblock"} <= set(m.codec):
        a = m[m.codec == "mini_jpeg"].set_index(["image", "point"])
        b = m[m.codec == "mini_jpeg_deblock"].set_index(["image", "point"])
        d = (b[["lpips", "lpips_vgg"]] - a[["lpips", "lpips_vgg"]]).groupby(level="point").mean()
        lines.append("deblocked minus plain mini-jpeg, by quality (positive = worse)\n" + d.round(4).to_string())
        lines.append("bd-rate of the deblocked decoder vs plain mini-jpeg (%%): lpips-alex %.1f, lpips-vgg %.1f" % (
            np.nanmean(an.bd_per_image(m, "mini_jpeg", "mini_jpeg_deblock", "lpips")),
            np.nanmean(an.bd_per_image(m, "mini_jpeg", "mini_jpeg_deblock", "lpips_vgg"))))
    text = "\n\n".join(lines)
    with open(os.path.join(out_dir, "tables", "robustness.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="lpips-vgg robustness check")
    ap.add_argument("--data", default="data/kodak")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    compute(a.data, a.out, a.limit)
