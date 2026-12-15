"""Regenerate Supplementary Table S1 of Tang & Sato (2026), Sensors 26:1248, with NumPy.

One program: seed NumPy's default generator (PCG64) with 42, then draw 14 normal values for each
of the six result columns in the order they appear in the table:

    value = rng.normal(mean, se * sqrt(14), 14)

The published cells carry 9 decimals (trailing zeros dropped). A cell counts as reproduced when
the generated value, rounded to 9 decimals, equals the published value. Writes compare.csv and
exits non-zero on any mismatch.
"""

import csv
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 14  # participants

# (column as named in the table, mean, standard error); in the table's column order
COLUMNS = [
    ("Correlation coefficient: Linear", 0.11, 0.06),
    ("Correlation coefficient: Random forest", 0.33, 0.09),
    ("Correlation coefficient: ResNet-50", 0.46, 0.06),
    ("Mean squared error: Linear", 2.88, 0.49),
    ("Mean squared error: Random forest", 1.45, 0.20),
    ("Mean squared error: ResNet-50", 1.17, 0.18),
]

rng = np.random.default_rng(42)
generated = {}
for name, mean, se in COLUMNS:
    generated[name] = rng.normal(mean, se * np.sqrt(N), N)   # stream positions continue column to column

rows = list(csv.DictReader(open(HERE / "supplementary_table_s1.csv", encoding="utf-8")))
assert len(rows) == N

out = []
ok = total = 0
per_col = {}
worst = 0.0
for i, row in enumerate(rows):
    rec = {"Participant": row["Participant"], "cell_row": i + 3}
    for j, (name, _, _) in enumerate(COLUMNS):
        pub_text = row[name]
        g = float(generated[name][i])
        pub = Decimal(pub_text)
        gen9 = Decimal(f"{g:.9f}")
        match = pub == gen9
        d = float(pub_text) - g
        worst = max(worst, abs(d))
        ok += match
        total += 1
        per_col.setdefault(name, [0, 0])
        per_col[name][0] += match
        per_col[name][1] += 1
        rec[f"{name}_published"] = pub_text
        rec[f"{name}_generated"] = repr(g)
        rec[f"{name}_diff"] = "0" if d == 0 else f"{d:.2e}"
    out.append(rec)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print("NumPy default_rng(42), normal(mean, SE*sqrt(14), 14) per column, in table order")
pos = 0
for name, mean, se in COLUMNS:
    k, n = per_col[name]
    print(f"  {name:40s} draws {pos:2d}-{pos + n - 1:2d}  mean {mean}, SE {se}: {k} of {n} cells")
    pos += n
print(f"largest |published - generated|: {worst:.2e} (half the last printed digit is 5e-10)")
print(f"{ok} of {total} cells of Supplementary Table S1 reproduced at the printed 9 decimals.")
sys.exit(0 if ok == total else 1)
