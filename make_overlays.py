"""Draw Supplementary Table S1's means and standard errors on the published Figure 5.

Figure 5 of the article ("Mean ± standard error of mean squared error (MSE; left) and Pearson
correlation coefficients (right)") is a raster image in the article PDF (page 8). This script
renders that image's area of the page at 6 pixels per point, reads each published bar top and
error-bar cap off the pixels, recomputes the same statistics from supplementary_table_s1.csv,
and writes:

  overlays/figure_5_overlay.png   published panel | same panel with the table's mean ± SE on top
  figure_comparison.csv           one row per bar: published reading and recomputed value

Needs sources/pmc/PMC12943909.1.pdf (the PMC Open Access copy of the article; not committed).
Axis calibration comes only from the figure's own tick marks (constants below).
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

import fetch_sources

fetch_sources.fetch()   # downloads what this script reads into sources/, if it is not there

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "pmc" / "PMC12943909.1.pdf"
PAGE = 7                                    # 0-based: page 8 of the PDF
CLIP = pymupdf.Rect(165.05, 389.86, 560.02, 512.63)   # the Figure 5 image on that page
ZOOM = 6                                    # pixels per point

# Tick calibration, in pixel rows of the rendered crop (ZOOM = 6). Each is the centre row of the
# tick mark drawn left of the y axis, measured on this rendering.
MSE_TICK_0, MSE_TICK_0_ROW = 0.0, 668.4     # left panel, tick labelled 0.0
MSE_TICK_1, MSE_TICK_1_ROW = 3.5, 77.7      # left panel, tick labelled 3.5
R_TICK_0, R_TICK_0_ROW = 0.0, 667.3         # right panel, tick labelled 0.0
R_TICK_1, R_TICK_1_ROW = 0.7, 35.9          # right panel, tick labelled 0.7
# The other labelled ticks, for the calibration check (printed, not drawn).
MSE_TICKS = {0.5: 584.0, 1.0: 499.6, 1.5: 415.4, 2.0: 330.7, 2.5: 246.5, 3.0: 162.3}
R_TICKS = {0.1: 577.7, 0.2: 486.5, 0.3: 397.3, 0.4: 305.9, 0.5: 216.5, 0.6: 125.1}

# Bar centres (pixel columns of the rendering) in the order Linear, RF, ResNet50.
MSE_BARS_X = [334, 664, 994]
R_BARS_X = [1556, 1868, 2182]
HALF_BAR = 130                              # half a bar's width in pixels

# Reading accuracy: bar tops and caps are read to about +-2 pixels of this rendering, which is
# about +-1.3 pixels of the embedded image (1545 x 481 pixels drawn over 395 x 123 points).
READ_PX = 2.0

# The mean parameters given to rng.normal() in replay.py, for comparison with the bar heights.
NORMAL_MEAN = {("MSE", "Linear"): 2.88, ("MSE", "Random forest"): 1.45, ("MSE", "ResNet-50"): 1.17,
               ("Pearson r", "Linear"): 0.11, ("Pearson r", "Random forest"): 0.33,
               ("Pearson r", "ResNet-50"): 0.46}


def to_value(row, t0, r0, t1, r1):
    return t0 + (row - r0) * (t1 - t0) / (r1 - r0)


def to_row(value, t0, r0, t1, r1):
    return r0 + (value - t0) * (r1 - r0) / (t1 - t0)


def render():
    page = pymupdf.open(PDF)[PAGE]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), clip=CLIP)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def read_bar(img, xc):
    """Published bar top and the two cap rows for the bar centred at column xc."""
    blue = (img[:, :, 2] > 150) & (img[:, :, 0] < 60)
    black = img.max(axis=2) < 90
    # bar top: first blue row, a third of the way from centre to edge (clear of the error bar)
    tops = [np.where(blue[:, x])[0].min() for x in (xc - HALF_BAR // 2, xc + HALF_BAR // 2)]
    top = float(np.mean(tops))
    # caps: rows where a horizontal black line at least 12 px wide crosses the centre
    wide = np.where(black[:, xc - 20:xc + 21].sum(axis=1) >= 12)[0]
    wide = wide[(wide > 40) & (wide < 655)]   # inside the plot frame, above the x axis
    groups = np.split(wide, np.where(np.diff(wide) > 2)[0] + 1)
    caps = [float(g.mean()) for g in groups if len(g)]
    return top, min(caps), max(caps)


def main():
    rows = list(csv.DictReader(open(HERE / "supplementary_table_s1.csv", encoding="utf-8")))
    compare = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    models = ["Linear", "Random forest", "ResNet-50"]
    img = render()

    out = []
    panels = [("MSE", "Mean squared error", MSE_BARS_X, (MSE_TICK_0, MSE_TICK_0_ROW, MSE_TICK_1, MSE_TICK_1_ROW), MSE_TICKS),
              ("Pearson r", "Correlation coefficient", R_BARS_X, (R_TICK_0, R_TICK_0_ROW, R_TICK_1, R_TICK_1_ROW), R_TICKS)]
    draw = []
    for label, group, xs, cal, ticks in panels:
        worst_tick = max(abs(to_value(r, *cal) - v) for v, r in ticks.items())
        print(f"{label}: calibration check, largest tick offset {worst_tick:.4f} axis units")
        unit = abs((cal[2] - cal[0]) / (cal[3] - cal[1]))       # axis units per pixel
        for model, xc in zip(models, xs):
            col = f"{group}: {model}"
            v = np.array([float(r[col]) for r in rows])
            n_rep = sum(1 for c in compare
                        if f"{float(c[col + '_generated']):.9f}".rstrip("0") == c[col + "_published"].rstrip("0"))
            mean, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            top, cap_hi, cap_lo = read_bar(img, xc)
            pub_mean, pub_hi, pub_lo = (to_value(top, *cal), to_value(cap_hi, *cal), to_value(cap_lo, *cal))
            tol = READ_PX * unit
            agree = all(abs(a - b) <= tol for a, b in
                        [(pub_mean, mean), (pub_hi, mean + se), (pub_lo, mean - se)])
            out.append({"panel": label, "bar": model, "file_values": len(v), "reproduced_cells": n_rep,
                        "file_mean": f"{mean:.4f}", "file_mean_minus_se": f"{mean - se:.4f}",
                        "file_mean_plus_se": f"{mean + se:.4f}",
                        "published_bar_top": f"{pub_mean:.4f}", "published_lower_cap": f"{pub_lo:.4f}",
                        "published_upper_cap": f"{pub_hi:.4f}",
                        "largest_difference": f"{max(abs(pub_mean - mean), abs(pub_hi - mean - se), abs(pub_lo - mean + se)):.4f}",
                        "tolerance": f"{tol:.4f}", "agree": "yes" if agree else "no",
                        "normal_mean_parameter": NORMAL_MEAN[(label, model)],
                        "bar_top_minus_parameter": f"{pub_mean - NORMAL_MEAN[(label, model)]:.4f}"})
            draw.append((xc, to_row(mean, *cal), to_row(mean - se, *cal), to_row(mean + se, *cal)))

    with open(HERE / "figure_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for o in out:
        print(f"  {o['panel']:9s} {o['bar']:13s} file {o['file_mean']} [{o['file_mean_minus_se']}, {o['file_mean_plus_se']}]"
              f"  figure {o['published_bar_top']} [{o['published_lower_cap']}, {o['published_upper_cap']}]"
              f"  (tolerance {o['tolerance']}): {o['agree']}")
    n_agree = sum(o["agree"] == "yes" for o in out)

    h, w_ = img.shape[:2]
    fig, axes = plt.subplots(2, 1, figsize=(w_ / 150, 2 * h / 150 + 1.0), dpi=150)
    for ax in axes:
        ax.imshow(img)
        ax.set_axis_off()
    axes[0].set_title("Figure 5 as published", fontsize=12)
    for xc, ym, ylo, yhi in draw:
        ax = axes[1]
        ax.plot([xc], [ym], marker="o", markersize=11, markerfacecolor="none", markeredgecolor="red",
                markeredgewidth=2.2, linestyle="none")
        ax.plot([xc, xc], [ylo, yhi], color="red", linewidth=1.6)
        for y in (ylo, yhi):
            ax.plot([xc - 30, xc + 30], [y, y], color="red", linewidth=2.2)
    axes[1].plot([], [], marker="o", markerfacecolor="none", markeredgecolor="red", color="red",
                 label="mean ± SE of the 14 table values (all reproduced by default_rng(42))")
    axes[1].legend(loc="upper center", fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.02))
    axes[1].set_title(f"Fig. 5: {n_agree} of {len(out)} bars and error bars equal the mean ± SE of "
                      f"Supplementary Table S1 (±{READ_PX:g} px)", fontsize=12)
    (HERE / "overlays").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(HERE / "overlays" / "figure_5_overlay.png", dpi=150)
    print(f"{n_agree} of {len(out)} bars agree; wrote overlays/figure_5_overlay.png and figure_comparison.csv")


if __name__ == "__main__":
    main()
