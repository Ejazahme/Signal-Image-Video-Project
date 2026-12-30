import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from names import codec as show
from scipy.stats import kendalltau, spearmanr

metric_names = {"psnr": "PSNR (dB)", "ssim": "SSIM", "msssim": "MS-SSIM", "lpips": "LPIPS (lower is better)"}
main_codecs = ["jpeg", "jpeg2000", "mini_jpeg", "bmshj2018", "mbt2018", "cheng2020"]
rates = [0.25, 0.5, 0.75, 1.0]
rng = np.random.default_rng(0)


def curves(df):
    return df.groupby(["codec", "family", "point"], as_index=False).mean(numeric_only=True).sort_values(["codec", "bpp"])


def plot_rd(c, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, m in zip(axes.ravel(), metric_names):
        for name, g in c.groupby("codec"):
            ax.plot(g["bpp"], g[m], marker="o", ms=3, lw=1.2, label=show(name))
        ax.set_xlabel("bits per pixel")
        ax.set_ylabel(metric_names[m])
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_scatter(df, out):
    colors = {"classic": "tab:blue", "learned": "tab:red", "custom": "tab:green"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, m in zip(axes, ("lpips", "msssim")):
        for fam, g in df.groupby("family"):
            ax.scatter(g["psnr"], g[m], s=4, alpha=0.35, color=colors.get(fam), label=fam)
        ax.set_xlabel("PSNR (dB)")
        ax.set_ylabel(metric_names[m])
        ax.grid(alpha=0.3)
    axes[0].legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def bd_rate(ref, test, metric):
    sign = -1.0 if metric.startswith("lpips") else 1.0
    q1, q2 = sign * ref[metric].values, sign * test[metric].values
    r1, r2 = np.log10(ref["bpp"].values), np.log10(test["bpp"].values)
    lo, hi = max(q1.min(), q2.min()), min(q1.max(), q2.max())
    if hi <= lo:
        return np.nan
    p1, p2 = np.polyfit(q1, r1, 3), np.polyfit(q2, r2, 3)
    i1, i2 = np.polyint(p1), np.polyint(p2)
    d = ((np.polyval(i2, hi) - np.polyval(i2, lo)) - (np.polyval(i1, hi) - np.polyval(i1, lo))) / (hi - lo)
    return (10 ** d - 1) * 100.0


def plot_bd_by_metric(bd, out):
    order = [c for c in ("cheng2020", "mbt2018", "bmshj2018", "jpeg2000", "mini_jpeg") if c in bd.index]
    metrics = list(metric_names)
    colors = {"psnr": "#1f77b4", "ssim": "#6baed6", "msssim": "#9ecae1", "lpips": "#d62728"}
    fig, ax = plt.subplots(figsize=(8.5, 4))
    w = 0.2
    x = np.arange(len(order))
    for k, m in enumerate(metrics):
        vals = bd.loc[order, m].values
        err = np.vstack([vals - bd.loc[order, m + " ci low"].values, bd.loc[order, m + " ci high"].values - vals])
        ax.bar(x + (k - 1.5) * w, vals, w, yerr=err, capsize=2, color=colors[m], label=metric_names[m].split(" (")[0])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([show(c) for c in order])
    ax.set_ylabel("BD-rate vs JPEG (%)\nnegative = fewer bits")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def bd_per_image(df, ref, test, metric):
    vals = []
    for img in sorted(df.image.unique()):
        r = df[(df.image == img) & (df.codec == ref)].sort_values("bpp")
        t = df[(df.image == img) & (df.codec == test)].sort_values("bpp")
        if len(r) >= 4 and len(t) >= 4:
            vals.append(bd_rate(r, t, metric))
    return np.array(vals, dtype=float)


def boot_mean(vals, n=1000):
    v = vals[~np.isnan(vals)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    means = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def bd_table(df, ref="jpeg", codecs=None):
    rows = []
    for name in sorted(codecs or df.codec.unique()):
        if name == ref:
            continue
        r = {"codec": name}
        for m in metric_names:
            mean, lo, hi = boot_mean(bd_per_image(df, ref, name, m))
            r[m] = mean
            r[m + " ci low"] = lo
            r[m + " ci high"] = hi
        rows.append(r)
    return pd.DataFrame(rows).set_index("codec")


def value_at(g, m, bpp):
    x, y = np.log10(g["bpp"].values), g[m].values
    o = np.argsort(x)
    x, y = x[o], y[o]
    if not (x[0] <= np.log10(bpp) <= x[-1]):
        return np.nan
    return float(np.interp(np.log10(bpp), x, y))


def conditions(df, codecs=None, rate_list=None):
    rows = []
    for (img, codec), g in df[df.codec.isin(codecs or main_codecs)].groupby(["image", "codec"]):
        for r in (rate_list or rates):
            row = {"image": img, "codec": codec, "rate": r}
            for m in metric_names:
                v = value_at(g, m, r)
                row[m] = -v if m == "lpips" else v
            rows.append(row)
    return pd.DataFrame(rows, columns=["image", "codec", "rate"] + list(metric_names)).dropna()


def family(codec):
    return "learned" if codec in ("bmshj2018", "mbt2018", "cheng2020") else "classic"


def pair_diffs(cond, m1, m2, images):
    out = {"classic-classic": ([], []), "classic-learned": ([], []), "learned-learned": ([], [])}
    sub = cond[cond.image.isin(images)]
    for (_, _), g in sub.groupby(["image", "rate"]):
        g = g.set_index("codec")
        for a, b in itertools.combinations(g.index, 2):
            key = "-".join(sorted([family(a), family(b)]))
            d1, d2 = g.loc[a, m1] - g.loc[b, m1], g.loc[a, m2] - g.loc[b, m2]
            if d1 == 0 or d2 == 0:
                continue
            out[key][0].append(d1)
            out[key][1].append(d2)
    return out


def concordance(cond, m1, m2, images):
    d = pair_diffs(cond, m1, m2, images)
    conc = {k: (float(np.mean(np.sign(v[0]) == np.sign(v[1]))) if len(v[0]) else np.nan) for k, v in d.items()}
    return conc, {k: len(v[0]) for k, v in d.items()}


def agreement_table(cond, boot=200):
    images = np.array(sorted(cond.image.unique()))
    rows = []
    for m1, m2 in [("psnr", "lpips"), ("ssim", "lpips"), ("psnr", "msssim"), ("ssim", "msssim"), ("psnr", "ssim")]:
        point, counts = concordance(cond, m1, m2, images)
        diffs = pair_diffs(cond, m1, m2, images)
        samples = [concordance(cond, m1, m2, rng.choice(images, len(images)))[0] for _ in range(boot)]
        for k in point:
            vals = [s[k] for s in samples if not np.isnan(s[k])]
            lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
            d1, d2 = diffs[k]
            tau = kendalltau(d1, d2)[0] if len(d1) > 2 else np.nan
            rho = spearmanr(d1, d2)[0] if len(d1) > 2 else np.nan
            rows.append({"metrics": "{} vs {}".format(m1, m2), "pair type": k, "pairs": counts[k],
                         "concordance": point[k], "ci low": lo, "ci high": hi, "tau": tau, "rho": rho})
    return pd.DataFrame(rows)


def tau_table(cond):
    rows = []
    for m1, m2 in [("psnr", "lpips"), ("ssim", "lpips"), ("psnr", "msssim"), ("ssim", "msssim")]:
        taus = []
        for _, g in cond.groupby(["image", "rate"]):
            if len(g) >= 4:
                taus.append(kendalltau(g[m1], g[m2])[0])
        rows.append({"metrics": "{} vs {}".format(m1, m2), "mean tau": np.nanmean(taus), "conditions": len(taus)})
    return pd.DataFrame(rows)


def deblock_table(df):
    a = df[df.codec == "mini_jpeg"].set_index(["image", "point"])
    rows = []
    for v in ("mini_jpeg_deblock", "mini_jpeg_blur"):
        b = df[df.codec == v].set_index(["image", "point"])
        r = {"variant": v}
        for m in metric_names:
            r[m] = float((b[m] - a[m]).mean())
        rows.append(r)
    return pd.DataFrame(rows).set_index("variant")


def timing_table(df, info_path):
    t = df.groupby("codec")[["enc_s", "dec_s"]].mean()
    if os.path.exists(info_path):
        p = pd.read_csv(info_path).groupby("codec")["parameters"].agg(["min", "max"]) / 1e6
        p.columns = ["params (M), lowest q", "params (M), highest q"]
        t = t.join(p)
    return t


def published_check(df, out):
    rows = []
    for ref, published in (("jpeg", -59.8), ("jpeg2000", -35.0)):
        if ref in set(df.codec) and "mbt2018" in set(df.codec):
            t = bd_table(df[df.codec.isin([ref, "mbt2018"])], ref=ref)
            rows.append({"mbt2018 against": ref, "published (plan, metric not stated)": published,
                         "measured psnr": t.loc["mbt2018", "psnr"], "measured msssim": t.loc["mbt2018", "msssim"]})
    if rows:
        t = pd.DataFrame(rows)
        t.to_csv(out, index=False)
        print("\ncomparison with published numbers (different encoders and rate points, so only roughly comparable)\n", t.round(1).to_string(index=False))


def save(df, path):
    df.to_csv(path)


def main():
    ap = argparse.ArgumentParser(description="make figures and tables from raw.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.out, "raw.csv"))
    fig_dir, tab_dir = os.path.join(a.out, "figures"), os.path.join(a.out, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)
    print("images:", df.image.nunique(), " codecs:", sorted(df.codec.unique()))

    c = curves(df)
    c.to_csv(os.path.join(tab_dir, "mean_curves.csv"), index=False)
    plot_rd(c[c.codec.isin(main_codecs)], os.path.join(fig_dir, "rd_curves.png"))
    plot_rd(c[c.codec.isin(["mini_jpeg", "mini_jpeg_deblock", "mini_jpeg_blur"])], os.path.join(fig_dir, "rd_deblock.png"))
    plot_scatter(df[df.codec.isin(main_codecs)], os.path.join(fig_dir, "psnr_vs_lpips.png"))

    bd = bd_table(df[df.codec.isin(main_codecs)])
    bd.to_csv(os.path.join(tab_dir, "bd_rate.csv"))
    plot_bd_by_metric(bd, os.path.join(fig_dir, "bd_by_metric.png"))
    print("\nbd-rate vs jpeg in percent (mean of per-image values), negative means fewer bits at equal quality\n", bd.round(1).to_string())

    cond = conditions(df)
    if cond.codec.nunique() >= 4:
        ag = agreement_table(cond)
        ag.to_csv(os.path.join(tab_dir, "agreement.csv"), index=False)
        tau = tau_table(cond)
        save(tau.set_index("metrics"), os.path.join(tab_dir, "tau.csv"))
        print("\nagreement\n", ag.round(3).to_string(index=False))
        print("\nkendall tau\n", tau.round(3).to_string(index=False))

    if {"mini_jpeg", "mini_jpeg_deblock"} <= set(df.codec):
        dt = deblock_table(df)
        save(dt, os.path.join(tab_dir, "deblock_gain.csv"))
        print("\nmean gain of post-processing over plain mini-jpeg\n", dt.round(4))

    published_check(df, os.path.join(tab_dir, "published_check.csv"))
    import hypotheses
    hypotheses.run(df, tab_dir)

    import robustness
    robustness.report(df, a.out)

    tt = timing_table(df, os.path.join(tab_dir, "codec_info.csv"))
    tt.columns = [c.replace("enc_s", "encode (s)").replace("dec_s", "decode (s)") for c in tt.columns]
    save(tt, os.path.join(tab_dir, "timing.csv"))
    print("\ntiming (seconds per image) and parameters\n", tt.round(3))


if __name__ == "__main__":
    main()
