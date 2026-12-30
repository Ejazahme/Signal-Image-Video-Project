import argparse
import csv
import os
import time

import data
import metrics
import registry

fields = ["image", "codec", "family", "point", "bpp", "psnr", "ssim", "msssim", "lpips", "blocking", "enc_s", "dec_s"]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["image"], r["codec"], r["point"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description="run all codecs and compute all metrics")
    ap.add_argument("--data", default="data/kodak")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None, help="use only the first n images")
    ap.add_argument("--codecs", default=None, help="comma separated subset of codec names")
    ap.add_argument("--no-learned", action="store_true", help="skip the compressai models")
    ap.add_argument("--resume", action="store_true", help="skip rows that are already in raw.csv")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    raw = os.path.join(a.out, "raw.csv")
    print("deblock parameters (c_alpha, c_beta), blur sigma:",
          registry.load_deblock_params(os.path.join(a.out, "tables", "deblock_params.json")))
    images = data.load_dataset(a.data, a.limit)
    codecs = registry.build(with_learned=not a.no_learned)
    if a.codecs:
        keep = a.codecs.split(",")
        codecs = [c for c in codecs if c.name in keep]

    seen = done_keys(raw) if a.resume else set()
    if not a.resume and os.path.exists(raw):
        os.remove(raw)
    new_file = not os.path.exists(raw)
    total = len(images) * sum(len(c.points) for c in codecs)
    count, t_start = 0, time.time()
    with open(raw, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        for name, img in images:
            for c in codecs:
                for p in c.points:
                    count += 1
                    if (name, c.name, str(p)) in seen:
                        continue
                    rec, bpp, te, td = c.run(img, p)
                    row = {"image": name, "codec": c.name, "family": c.family, "point": p,
                           "bpp": bpp, "enc_s": te, "dec_s": td}
                    row.update(metrics.all_metrics(img, rec))
                    w.writerow(row)
                f.flush()
            print("{}  {}/{} runs  {:.0f}s".format(name, count, total, time.time() - t_start), flush=True)

    if not a.no_learned:
        import codecs_learned as cl
        with open(os.path.join(a.out, "tables", "codec_info.csv"), "w") as g:
            g.write("codec,quality,parameters\n")
            for n, qs in cl.quality_ranges.items():
                for q in qs:
                    g.write("{},{},{}\n".format(n, q, cl.model_info(n, q)))
    print("finished, results in", raw)


if __name__ == "__main__":
    main()
