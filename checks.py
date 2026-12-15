"""Checks on Supplementary Table S1 that need no random-number generator.

Reads supplementary_table_s1.csv (the published cells) and figure_comparison.csv (written by
make_overlays.py) and prints numbered observations.
"""

import csv
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "supplementary_table_s1.csv", encoding="utf-8")))
cols = list(rows[0])[1:]
V = {c: np.array([float(r[c]) for r in rows]) for c in cols}
n = len(rows)
R = "Correlation coefficient: "
M = "Mean squared error: "

# The (mean, SE) given to rng.normal() in replay.py
PARAM = {R + "Linear": (0.11, 0.06), R + "Random forest": (0.33, 0.09), R + "ResNet-50": (0.46, 0.06),
         M + "Linear": (2.88, 0.49), M + "Random forest": (1.45, 0.20), M + "ResNet-50": (1.17, 0.18)}

print(f"1. Column summaries of the table (n = {n} participants) next to the constants of the "
      "replay (rng.normal(mean, SE*sqrt(14), 14)):")
for c in cols:
    v = V[c]
    se = v.std(ddof=1) / np.sqrt(n)
    print(f"   {c:40s} table mean {v.mean():.4f}, SE {se:.4f}, min {v.min():.4f}, max {v.max():.4f}"
          f"   | replay constants mean {PARAM[c][0]}, SE {PARAM[c][1]}")

print("\n2. Least-squares fit of each column on its 14 standard-normal draws (default_rng(42), "
      "draws 0-83 in column order): intercept and slope / sqrt(14).")
z = np.random.default_rng(42).standard_normal(6 * n).reshape(6, n)
for k, c in enumerate(cols):
    b, a = np.polyfit(z[k], V[c], 1)
    print(f"   {c:40s} intercept {a:.9f}, slope/sqrt(14) {b / np.sqrt(n):.9f}")

print("\n3. The paper's six one-tailed paired t-tests (Results 3.2), recomputed from the table. "
      "d = mean difference / SD of differences.")
tests = [  # (label, better, worse, metric, reported t, reported p, reported d)
    ("ResNet-50 vs linear, MSE", M + "ResNet-50", M + "Linear", "mse", 5.68, "< 0.001", 1.52),
    ("ResNet-50 vs linear, r", R + "ResNet-50", R + "Linear", "r", 5.30, "< 0.001", 1.42),
    ("RF vs linear, MSE", M + "Random forest", M + "Linear", "mse", 3.83, "0.001", 1.02),
    ("RF vs linear, r", R + "Random forest", R + "Linear", "r", 2.66, "0.009", 0.71),
    ("ResNet-50 vs RF, MSE", M + "ResNet-50", M + "Random forest", "mse", 2.38, "0.017", 0.64),
    ("ResNet-50 vs RF, r", R + "ResNet-50", R + "Random forest", "r", 2.09, "0.033", 0.56),
]
for label, a, b, metric, t_rep, p_rep, d_rep in tests:
    variants = [("raw values", V[a], V[b])]
    if metric == "r":
        variants.append(("Fisher z = atanh(r)", np.arctanh(V[a]), np.arctanh(V[b])))
    print(f"   {label}: paper t(13) = {t_rep}, p {p_rep}, d = {d_rep}")
    for name, x, y in variants:
        d = (y - x) if metric == "mse" else (x - y)
        t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
        p = stats.t.sf(t, n - 1)
        print(f"      {name:20s} t = {t:.3f}, one-tailed p = {p:.4f}, d = {d.mean() / d.std(ddof=1):.3f}")

print("\n4. Value ranges: correlations between "
      f"{min(V[c].min() for c in cols[:3]):.3f} and {max(V[c].max() for c in cols[:3]):.3f}; "
      f"{int(sum((V[c] < 0).sum() for c in cols[:3]))} negative correlations "
      f"(all in the linear column: {int((V[R + 'Linear'] < 0).sum())}); "
      f"MSE between {min(V[c].min() for c in cols[3:]):.3f} and {max(V[c].max() for c in cols[3:]):.3f}.")

dec = [len(r[c].split(".")[1]) for r in rows for c in cols]
print(f"\n5. Printed precision: {dec.count(9)} of {len(dec)} cells have 9 decimals; "
      f"{len(dec) - dec.count(9)} have fewer ({sorted(set(dec))}), each consistent with a "
      "trailing zero dropped after rounding to 9 decimals.")

fc = list(csv.DictReader(open(HERE / "figure_comparison.csv", encoding="utf-8")))
print(f"\n6. Figure 5 (raster, read off the article PDF by make_overlays.py): "
      f"{sum(r['agree'] == 'yes' for r in fc)} of {len(fc)} bars and their error-bar caps equal the "
      "table's mean ± SE within the reading tolerance.")
for r in fc:
    print(f"   {r['panel']:9s} {r['bar']:13s} table {r['file_mean']} [{r['file_mean_minus_se']}, "
          f"{r['file_mean_plus_se']}]  figure {r['published_bar_top']} [{r['published_lower_cap']}, "
          f"{r['published_upper_cap']}]  largest difference {r['largest_difference']} "
          f"(tolerance {r['tolerance']});  bar top - normal() mean constant = {r['bar_top_minus_parameter']}")
