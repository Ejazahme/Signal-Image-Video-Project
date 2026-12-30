import json
import os
import warnings

import numpy as np
import pandas as pd

import analysis as an

learned = ["bmshj2018", "mbt2018", "cheng2020"]
classic = ["jpeg", "jpeg2000"]
win_rates_at = [0.15, 0.25, 0.4, 0.5, 0.75, 1.0, 1.5]
fine = np.round(np.geomspace(0.1, 2.0, 40), 4)
rng = np.random.default_rng(1)
warnings.filterwarnings("ignore", category=RuntimeWarning)

rules = """decision rules, fixed before looking at results
H1  supported for a metric if the best learned codec beats the best classic codec on at least 75 percent of the
    images at both 0.25 and 0.5 bpp. the crossover is the highest bitrate at which the mean curve of the best
    learned codec is still above the mean curve of the best classic codec.
H2  supported if the concordance of (psnr, lpips) on classic-learned pairs is lower than on classic-classic pairs
    and the 95 percent bootstrap intervals do not overlap. unclear if only the point estimates differ.
H3  supported if both hold: (a) at low bitrate (mini-jpeg quality 5 to 20) the deblocked decoder lowers the blocking
    measure compared with plain mini-jpeg, with a 95 percent bootstrap interval over images that excludes zero;
    (b) its bd-rate gain over plain mini-jpeg is larger (more negative) on both lpips and ms-ssim than on psnr,
    with a 95 percent bootstrap interval of the difference that excludes zero.
    the blocking measure is the mean luma step across 8x8 borders divided by the mean step elsewhere, minus the
    same ratio of the original image (0 means no excess blocking).
"""


def best(cond, codecs, metric):
    g = cond[cond.codec.isin(codecs)].groupby(["image", "rate"])[metric].max()
    return g


def win_rate_table(df):
    cond = an.conditions(df, learned + classic, win_rates_at)
    rows = []
    for m in an.metric_names:
        bl, bc = best(cond, learned, m), best(cond, classic, m)
        both = pd.concat([bl.rename("l"), bc.rename("c")], axis=1).dropna()
        for r, g in both.groupby(level="rate"):
            rows.append({"metric": m, "rate": r, "images": len(g), "learned wins": float((g.l > g.c).mean())})
    return pd.DataFrame(rows)


def curve_arrays(df, codecs, metric):
    out = {}
    for img, gi in df[df.codec.isin(codecs)].groupby("image"):
        vals = []
        for _, g in gi.groupby("codec"):
            vals.append([an.value_at(g, metric, r) for r in fine])
        if vals:
            v = np.array(vals, dtype=float)
            out[img] = np.nanmax(v, axis=0) if not np.all(np.isnan(v)) else np.full(len(fine), np.nan)
    return out


def mean_diff(lc, cc, imgs, min_images):
    diffs = np.array([lc[i] - cc[i] for i in imgs])
    n = np.sum(~np.isnan(diffs), axis=0)
    d = np.where(n >= min_images, np.nanmean(np.where(np.isnan(diffs), 0, diffs), axis=0) * len(imgs) / np.maximum(n, 1), np.nan)
    return d


def crossover(lc, cc, imgs, min_images):
    d = mean_diff(lc, cc, imgs, min_images)
    above = np.where(d > 0)[0]
    return float(fine[above.max()]) if len(above) else np.nan


def crossover_table(df, boot=300):
    rows = []
    sign = {"lpips": -1.0}
    for m in an.metric_names:
        d2 = df.copy()
        d2[m] = d2[m] * sign.get(m, 1.0)
        lc, cc = curve_arrays(d2, learned, m), curve_arrays(d2, classic, m)
        imgs = np.array(sorted(set(lc) & set(cc)))
        if len(imgs) == 0:
            continue
        min_images = len(imgs) // 2
        d = mean_diff(lc, cc, imgs, min_images)
        defined = ~np.isnan(d)
        lo_r, hi_r = float(fine[defined].min()), float(fine[defined].max())
        everywhere = bool(np.all(d[defined] > 0))
        point = crossover(lc, cc, imgs, min_images)
        samples = [crossover(lc, cc, rng.choice(imgs, len(imgs)), min_images) for _ in range(boot)]
        valid = [s for s in samples if not np.isnan(s)]
        lo, hi = np.percentile(valid, [2.5, 97.5]) if valid else (np.nan, np.nan)
        rows.append({"metric": m, "range from bpp": lo_r, "range to bpp": hi_r,
                     "learned better over whole range": "yes" if everywhere else "no",
                     "crossover bpp": np.nan if everywhere else point,
                     "ci low": np.nan if everywhere else lo, "ci high": np.nan if everywhere else hi})
    return pd.DataFrame(rows)


def agreement_without_mini(df):
    import analysis
    codecs = [c for c in analysis.main_codecs if c != "mini_jpeg"]
    cond = analysis.conditions(df, codecs)
    imgs = np.array(sorted(cond.image.unique()))
    rows = []
    for m1, m2 in (("psnr", "lpips"), ("ssim", "lpips")):
        conc, n = analysis.concordance(cond, m1, m2, imgs)
        for k in conc:
            rows.append({"metrics": "%s vs %s" % (m1, m2), "pair type": k, "pairs": n[k], "concordance": conc[k]})
    pair = cond[cond.codec.isin(["jpeg", "jpeg2000"])].pivot_table(index=["image", "rate"], columns="codec", values=["psnr", "lpips"])
    if len(pair):
        d1 = pair["psnr"]["jpeg"] - pair["psnr"]["jpeg2000"]
        d2 = pair["lpips"]["jpeg"] - pair["lpips"]["jpeg2000"]
        rows.append({"metrics": "psnr vs lpips", "pair type": "jpeg vs jpeg2000 only", "pairs": len(d1),
                     "concordance": float((np.sign(d1) == np.sign(d2)).mean())})
    return pd.DataFrame(rows)


def h1_verdicts(wins):
    out = {}
    for m, g in wins.groupby("metric"):
        ok = [g[g.rate == r]["learned wins"].mean() >= 0.75 for r in (0.25, 0.5)]
        out[m] = "supported" if all(ok) else "not supported"
    return out


def h2_verdict(df):
    cond = an.conditions(df)
    if cond.codec.nunique() < 4:
        return "not testable", None
    ag = an.agreement_table(cond)
    a = ag[ag.metrics == "psnr vs lpips"].set_index("pair type")
    if "classic-learned" not in a.index or a.loc["classic-learned", "pairs"] == 0:
        return "not testable", ag
    cl, cc = a.loc["classic-learned"], a.loc["classic-classic"]
    if cl.concordance < cc.concordance and cl["ci high"] < cc["ci low"]:
        return "supported", ag
    if cl.concordance < cc.concordance:
        return "unclear (lower but intervals overlap)", ag
    return "not supported", ag


low_q = 20


def deblock_by_level(df):
    a = df[df.codec == "mini_jpeg"].set_index(["image", "point"])
    rows = []
    cols = list(an.metric_names) + ["blocking"]
    for v in ("mini_jpeg_deblock", "mini_jpeg_blur"):
        b = df[df.codec == v].set_index(["image", "point"])
        d = (b[cols] - a[cols]).reset_index()
        g = d.groupby("point")[cols].mean().reset_index()
        g.insert(0, "variant", v)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def low_rate_blocking(df, boot=1000):
    a = df[(df.codec == "mini_jpeg") & (df.point <= low_q)].set_index(["image", "point"])
    b = df[(df.codec == "mini_jpeg_deblock") & (df.point <= low_q)].set_index(["image", "point"])
    d = (b["blocking"] - a["blocking"]).groupby("image").mean().values
    means = [rng.choice(d, len(d)).mean() for _ in range(boot)]
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(a["blocking"].mean())


def h3_result(df, boot=1000):
    if not {"mini_jpeg", "mini_jpeg_deblock"} <= set(df.codec) or "blocking" not in df:
        return "not testable", None
    per = {m: an.bd_per_image(df, "mini_jpeg", "mini_jpeg_deblock", m) for m in an.metric_names}
    n = min(len(v) for v in per.values())
    per = {m: v[:n] for m, v in per.items()}
    rows, ok = [], []
    for m in ("ssim", "msssim", "lpips"):
        d = per[m] - per["psnr"]
        d = d[~np.isnan(d)]
        means = [rng.choice(d, len(d)).mean() for _ in range(boot)]
        lo, hi = np.percentile(means, [2.5, 97.5])
        rows.append({"metric": m, "bd gain": float(np.nanmean(per[m])), "psnr bd gain": float(np.nanmean(per["psnr"])),
                     "difference to psnr": float(d.mean()), "ci low": lo, "ci high": hi})
        if m in ("msssim", "lpips"):
            ok.append(hi < 0)
    mean_d, lo, hi, plain = low_rate_blocking(df)
    part_a = hi < 0
    rows.append({"metric": "blocking at q<=%d (plain mini-jpeg mean %.3f)" % (low_q, plain), "bd gain": mean_d,
                 "psnr bd gain": np.nan, "difference to psnr": np.nan, "ci low": lo, "ci high": hi})
    verdict = "supported" if (part_a and all(ok)) else "not supported"
    detail = "(a) blocking reduced at low rate: %s, (b) larger gain on lpips and ms-ssim than on psnr: %s" % (part_a, all(ok))
    return verdict + "  " + detail, pd.DataFrame(rows)


def run(df, tab_dir):
    lines = [rules]
    learned_present = [c for c in learned if c in set(df.codec)]
    if learned_present and set(classic) <= set(df.codec):
        wins = win_rate_table(df)
        wins.to_csv(os.path.join(tab_dir, "win_rates.csv"), index=False)
        cx = crossover_table(df)
        cx.to_csv(os.path.join(tab_dir, "crossover.csv"), index=False)
        lines.append("H1 verdict per metric: " + json.dumps(h1_verdicts(wins)))
        lines.append("win rates of the best learned codec against the best classic codec\n" + wins.round(2).to_string(index=False))
        lines.append("crossover, descriptive only (range = bitrates where at least half of the images have both curves)\n" + cx.round(2).to_string(index=False))
    else:
        lines.append("H1 not testable: learned codecs missing in raw.csv")
    v2, ag = h2_verdict(df)
    lines.append("H2 verdict: " + v2)
    if set(learned) & set(df.codec) and {"jpeg", "jpeg2000"} <= set(df.codec):
        wm = agreement_without_mini(df)
        wm.to_csv(os.path.join(tab_dir, "agreement_without_mini.csv"), index=False)
        lines.append("exploratory, after the run: agreement without mini_jpeg (near copy of jpeg)\n" + wm.round(3).to_string(index=False))
    if {"mini_jpeg", "mini_jpeg_deblock"} <= set(df.codec) and "blocking" in df:
        lv = deblock_by_level(df)
        lv.to_csv(os.path.join(tab_dir, "deblock_by_level.csv"), index=False)
        lines.append("change of the deblocked and blurred decoders per quality level (variant minus plain mini-jpeg)\n" + lv.round(4).to_string(index=False))
    v3, t3 = h3_result(df)
    lines.append("H3 verdict: " + v3)
    if t3 is not None:
        t3.to_csv(os.path.join(tab_dir, "h3_deblock_bd.csv"), index=False)
        lines.append(t3.round(3).to_string(index=False))
    text = "\n\n".join(lines)
    with open(os.path.join(tab_dir, "verdict.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
