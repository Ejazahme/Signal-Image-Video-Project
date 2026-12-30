import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#444444", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#444444", lw=1.2))


def main():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    blue, green, orange, grey = "#dbe9f6", "#e2f0d9", "#fde9d9", "#eeeeee"
    box(ax, 0.1, 1.5, 1.3, 0.9, "24 Kodak\nimages", grey)
    box(ax, 1.8, 2.5, 2.2, 0.8, "JPEG, JPEG2000\n(Pillow)", blue)
    box(ax, 1.8, 1.55, 2.2, 0.8, "bmshj2018, mbt2018,\ncheng2020 (CompressAI)", blue)
    box(ax, 1.8, 0.6, 2.2, 0.8, "own mini-JPEG\n+ deblocking filter", green)
    box(ax, 4.4, 1.5, 1.5, 0.9, "real bitstream\nbits per pixel", orange)
    box(ax, 6.3, 2.2, 1.5, 0.8, "PSNR, SSIM\n(own code)", grey)
    box(ax, 6.3, 1.1, 1.5, 0.8, "MS-SSIM, LPIPS\n(libraries)", grey)
    box(ax, 8.2, 2.5, 1.65, 0.8, "RD curves,\nBD-rate", grey)
    box(ax, 8.2, 1.55, 1.65, 0.8, "metric agreement,\nhypothesis tests", grey)
    box(ax, 8.2, 0.6, 1.65, 0.8, "crops, error\nspectrum, blocking", grey)
    for y in (2.9, 1.95, 1.0):
        arrow(ax, 1.4, 1.95, 1.8, y)
        arrow(ax, 4.0, y, 4.4, 1.95)
    for y in (2.6, 1.5):
        arrow(ax, 5.9, 1.95, 6.3, y)
    for y in (2.9, 1.95, 1.0):
        arrow(ax, 7.8, 2.1 if y > 1.5 else 1.5, 8.2, y)
    out = os.path.join("results", "figures", "workflow.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
