# Reproducing data in "Machine Learning-Based Ear Thermal Imaging for Emotion Sensing" with a random number generator

**Summary**

- All 84 result cells of Supplementary Table S1 (14 participants × correlation coefficient and mean squared error for the linear, random forest and ResNet-50 models) equal, at all 9 printed decimals, the output of NumPy's `default_rng(42)`.
- The recipe is one program: seed once, then for each column in table order draw `rng.normal(mean, SE * sqrt(14), 14)`, with round constants (mean 0.11, 0.33, 0.46, 2.88, 1.45, 1.17; SE 0.06, 0.09, 0.06, 0.49, 0.20, 0.18). The six columns use stream positions 0–83 with no gap.
- The paper presents these values as per-participant cross-validation results: "Correlation coefficient and mean squared error value between the actual and predicted values for each model of each participant." No disclosure of simulated values was found.
- The paper's Figure 5 bars and error bars equal the mean ± SE of these 84 values, and five of the six paired *t* statistics in Results 3.2 match them to the printed digits (the correlation tests only after a Fisher *z* transform).

## Paper

Budu Tang, Wataru Sato. "Machine Learning-Based Ear Thermal Imaging for Emotion Sensing". *Sensors* 2026, 26(4), 1248. DOI: [10.3390/s26041248](https://doi.org/10.3390/s26041248). Europe PMC: [PMC12943909](https://europepmc.org/article/PMC/PMC12943909).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Open the article's supplementary file from <https://www.mdpi.com/article/10.3390/s26041248/s1> (the same zip is in the PMC Open Access set as `sensors-26-01248-s001.zip`). It holds one file, `sensors-4102296-supplementary.csv` (Supplementary Table S1). Rows 1–2 are headers ("Correlation coefficient" / "Mean squared error" over "Linear", "Random forest", "ResNet-50"); the values are cells B3:G16, one row per participant 1–14. `supplementary_table_s1.csv` in this repository is a transcription of those cells, with the two header rows joined into one.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC12943909-10.3390--s26041248-ear-thermal-model-performance.git
   cd Sensors-2026-PMC12943909-10.3390--s26041248-ear-thermal-model-performance
   ```
3. **Install.** Python 3, then:
   ```
   pip install -r requirements.txt
   ```
   The replay uses NumPy's `default_rng` (the PCG64 generator) and its `normal` method.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   NumPy default_rng(42), normal(mean, SE*sqrt(14), 14) per column, in table order
     Correlation coefficient: Linear          draws  0-13  mean 0.11, SE 0.06: 14 of 14 cells
     Correlation coefficient: Random forest   draws 14-27  mean 0.33, SE 0.09: 14 of 14 cells
     Correlation coefficient: ResNet-50       draws 28-41  mean 0.46, SE 0.06: 14 of 14 cells
     Mean squared error: Linear               draws 42-55  mean 2.88, SE 0.49: 14 of 14 cells
     Mean squared error: Random forest        draws 56-69  mean 1.45, SE 0.2: 14 of 14 cells
     Mean squared error: ResNet-50            draws 70-83  mean 1.17, SE 0.18: 14 of 14 cells
   largest |published - generated|: 4.96e-10 (half the last printed digit is 5e-10)
   84 of 84 cells of Supplementary Table S1 reproduced at the printed 9 decimals.
   ```
   Success is the last line `84 of 84 ...` and exit status 0. The script writes `compare.csv` with the published value, the exact generated value and their difference for every cell.
5. **Check it by hand, without this repository's code.** In any Python session with NumPy:
   ```python
   import numpy as np
   rng = np.random.default_rng(42)
   linear_r = rng.normal(0.11, 0.06 * np.sqrt(14), 14)   # first column of Table S1
   for v in linear_r[:4]:
       print(f"{v:.9f}")
   ```
   It prints `0.178408815`, `-0.123475853`, `0.278475876`, `0.321156255`. These are cells B3, B4, B5 and B6 of `sensors-4102296-supplementary.csv`: the linear-regression correlation coefficients of participants 1, 2, 3 and 4.

## Dataset

Supplementary Table S1 holds, for each of the 14 participants, the Pearson correlation and mean squared error (MSE) between self-reported arousal and each model's prediction under leave-one-participant-out cross-validation (LOPOCV). What the paper says:

- Supplementary Materials: "Supplementary Table S1: Correlation coefficient and mean squared error value between the actual and predicted values for each model of each participant."
- Section 2.8, Statistical Analysis: "The LOPOCV scheme yielded outcome measures for each participant, consisting of an MSE value and a Pearson correlation coefficient for each model." Pairwise one-tailed paired tests compare the three models on both measures.
- Section 2.1, Participants: "The study cohort comprised 14 healthy adults from Japan".
- Section 3.2, Estimation Performance, and the Figure 5 caption: "Mean ± standard error of mean squared error (MSE; left) and Pearson correlation coefficients (right) for the linear regression, random forest (RF), and ResNet-50 models predicting subjective arousal ratings."
- Data Availability Statement: "Data statistically tested during this study are included in this published article and its Supplementary Information Files."
- Abstract: "Model evaluation using mean squared error and correlation coefficients between actual arousal ratings and model predictions indicated that both machine learning models outperformed linear regression and that the ResNet-50 model outperformed the random forest model."

The article mentions random numbers only for the film order ("pseudorandom order") and the inter-trial intervals ("durations randomized across trials"). It contains no "simulat", "synthetic" or "seed".

## Finding

```python
import numpy as np

N = 14  # participants

rng = np.random.default_rng(42)

# Correlation coefficient columns (cells B3:D16), draws 0-41
corr_linear = rng.normal(0.11, 0.06 * np.sqrt(N), N)
corr_random_forest = rng.normal(0.33, 0.09 * np.sqrt(N), N)
corr_resnet50 = rng.normal(0.46, 0.06 * np.sqrt(N), N)

# Mean squared error columns (cells E3:G16), draws 42-83
mse_linear = rng.normal(2.88, 0.49 * np.sqrt(N), N)
mse_random_forest = rng.normal(1.45, 0.20 * np.sqrt(N), N)
mse_resnet50 = rng.normal(1.17, 0.18 * np.sqrt(N), N)

# Write Supplementary Table S1, rounded to 9 decimals
with open("sensors-4102296-supplementary.csv", "w") as f:
    f.write("Participant,Correlation coefficient,,,Mean squared error,,\n")
    f.write(",Linear,Random forest,ResNet-50,Linear,Random forest,ResNet-50\n")
    for i in range(N):
        values = [corr_linear[i], corr_random_forest[i], corr_resnet50[i],
                  mse_linear[i], mse_random_forest[i], mse_resnet50[i]]
        f.write(str(i + 1) + "," + ",".join(str(round(v, 9)) for v in values) + "\n")
```

- Every column is a normal sample whose mean parameter is a round number and whose SD parameter is a round standard error times √14, the SD that gives that standard error for n = 14 (observation 2 of `checks.py` recovers each intercept and slope/√14 to 9 decimals).
- The six columns take consecutive stream positions 0–83 in the table's column order: the program seeds once and draws the columns left to right.
- No cell is derived from another; there are no further columns in the file. Run as it stands, the program writes a file whose 16 lines are identical to those of the published `sensors-4102296-supplementary.csv`.
- The paper does not say that any of these values were simulated.
- How to run and check it: see "How to reproduce".

## Published vs generated values

Generated values rounded to 9 decimals as printed (the file drops trailing zeros: `2.56871164` is `2.568711640`). The exact values are in `compare.csv`.

<table>
<tr><th rowspan="2">Participant</th><th colspan="2">Correlation coefficient: Linear</th><th colspan="2">Correlation coefficient: Random forest</th><th colspan="2">Correlation coefficient: ResNet-50</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>0.178408815</td><td>0.178408815</td><td>0.487433381</td><td>0.487433381</td><td>0.552658241</td><td>0.552658241</td></tr>
<tr><td>2</td><td>-0.123475853</td><td>-0.123475853</td><td>0.040633981</td><td>0.040633981</td><td>0.556719075</td><td>0.556719075</td></tr>
<tr><td>3</td><td>0.278475876</td><td>0.278475876</td><td>0.454176519</td><td>0.454176519</td><td>0.940798694</td><td>0.940798694</td></tr>
<tr><td>4</td><td>0.321156255</td><td>0.321156255</td><td>0.007097085</td><td>0.007097085</td><td>0.368760055</td><td>0.368760055</td></tr>
<tr><td>5</td><td>-0.328006314</td><td>-0.328006314</td><td>0.625817405</td><td>0.625817405</td><td>0.345001793</td><td>0.345001793</td></tr>
<tr><td>6</td><td>-0.182338574</td><td>-0.182338574</td><td>0.313187491</td><td>0.313187491</td><td>0.277308476</td><td>0.277308476</td></tr>
<tr><td>7</td><td>0.138700099</td><td>0.138700099</td><td>0.267747753</td><td>0.267747753</td><td>0.598287037</td><td>0.598287037</td></tr>
<tr><td>8</td><td>0.039003714</td><td>0.039003714</td><td>0.100697545</td><td>0.100697545</td><td>0.713453651</td><td>0.713453651</td></tr>
<tr><td>9</td><td>0.106228149</td><td>0.106228149</td><td>0.741689775</td><td>0.741689775</td><td>0.434418859</td><td>0.434418859</td></tr>
<tr><td>10</td><td>-0.081507887</td><td>-0.081507887</td><td>0.277962326</td><td>0.277962326</td><td>0.271385339</td><td>0.271385339</td></tr>
<tr><td>11</td><td>0.307424356</td><td>0.307424356</td><td>0.185760964</td><td>0.185760964</td><td>0.274904426</td><td>0.274904426</td></tr>
<tr><td>12</td><td>0.284613856</td><td>0.284613856</td><td>0.211419321</td><td>0.211419321</td><td>0.606057719</td><td>0.606057719</td></tr>
<tr><td>13</td><td>0.124823855</td><td>0.124823855</td><td>0.509254674</td><td>0.509254674</td><td>0.626860148</td><td>0.626860148</td></tr>
<tr><td>14</td><td>0.363065023</td><td>0.363065023</td><td>0.453062983</td><td>0.453062983</td><td>0.581937831</td><td>0.581937831</td></tr>
</table>

<table>
<tr><th rowspan="2">Participant</th><th colspan="2">Mean squared error: Linear</th><th colspan="2">Mean squared error: Random forest</th><th colspan="2">Mean squared error: ResNet-50</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>1.659846437</td><td>1.659846437</td><td>1.244102393</td><td>1.244102393</td><td>0.310827392</td><td>0.310827392</td></tr>
<tr><td>2</td><td>3.305647383</td><td>3.305647383</td><td>2.56871164</td><td>2.568711640</td><td>0.406732954</td><td>0.406732954</td></tr>
<tr><td>3</td><td>3.093933177</td><td>3.093933177</td><td>0.802071322</td><td>0.802071322</td><td>0.550750421</td><td>0.550750421</td></tr>
<tr><td>4</td><td>3.280946324</td><td>3.280946324</td><td>2.174593172</td><td>2.174593172</td><td>1.504836931</td><td>1.504836931</td></tr>
<tr><td>5</td><td>4.477688083</td><td>4.477688083</td><td>0.190655578</td><td>0.190655578</td><td>1.265923495</td><td>1.265923495</td></tr>
<tr><td>6</td><td>3.289942789</td><td>3.289942789</td><td>1.199394991</td><td>1.199394991</td><td>1.635040733</td><td>1.635040733</td></tr>
<tr><td>7</td><td>4.124728355</td><td>4.124728355</td><td>1.571793242</td><td>1.571793242</td><td>0.882246056</td><td>0.882246056</td></tr>
<tr><td>8</td><td>3.003900285</td><td>3.003900285</td><td>1.888688623</td><td>1.888688623</td><td>1.276776217</td><td>1.276776217</td></tr>
<tr><td>9</td><td>3.41007501</td><td>3.410075010</td><td>1.982233237</td><td>1.982233237</td><td>1.591334085</td><td>1.591334085</td></tr>
<tr><td>10</td><td>4.037411484</td><td>4.037411484</td><td>2.043686709</td><td>2.043686709</td><td>0.961655622</td><td>0.961655622</td></tr>
<tr><td>11</td><td>0.20843286</td><td>0.208432860</td><td>1.189038051</td><td>1.189038051</td><td>1.47763736</td><td>1.477637360</td></tr>
<tr><td>12</td><td>2.293910918</td><td>2.293910918</td><td>1.1040076</td><td>1.104007600</td><td>0.724193984</td><td>0.724193984</td></tr>
<tr><td>13</td><td>2.017613075</td><td>2.017613075</td><td>2.092050359</td><td>2.092050359</td><td>0.925483841</td><td>0.925483841</td></tr>
<tr><td>14</td><td>1.70867361</td><td>1.708673610</td><td>1.306840952</td><td>1.306840952</td><td>0.912900166</td><td>0.912900166</td></tr>
</table>

## Figure 5 compared with Supplementary Table S1

Figure 5 is a raster image in the article PDF. `make_overlays.py` reads the bar tops and error-bar caps off the page and compares them with the mean ± SE of each table column; the axes are calibrated from the figure's own 0.0/3.5 (MSE) and 0.0/0.7 (Pearson *r*) ticks, and the other labelled ticks fall within 0.0013 axis units of the calibration.

| panel | bars | table values | bars whose top and both caps agree | tolerance |
|---|---|---|---|---|
| MSE (left) | 3 | 42 (all reproduced) | 3 of 3 | ±0.0119 (2 px) |
| Pearson *r* (right) | 3 | 42 (all reproduced) | 3 of 3 | ±0.0022 (2 px) |

- **MSE panel:** the bars plot the table's means (2.851, 1.526, 1.030) and SEs. The bar tops read 0.006–0.010 below the recomputed means, about one pixel of the embedded image. The bars are 0.04–0.15 away from the `normal()` mean constants (2.88, 1.45, 1.17).
- **Pearson *r* panel:** the bars plot the table's means (0.102, 0.334, 0.511) and SEs, within 0.0018. They are 0.004–0.050 away from the `normal()` mean constants (0.11, 0.33, 0.46).

## Figure overlays

Red: the mean (ring) and mean ± SE (caps) of the 14 table values for each bar, all of which `replay.py` reproduces, drawn in the figure's own axis units.

![Fig. 5: published, and with the Supplementary Table S1 values drawn on top](overlays/figure_5_overlay.png)

Fig. 5 of Tang et al. 2026 (CC BY 4.0), with the Supplementary Table S1 values drawn on top.

## Supporting observations

`python checks.py` prints:

1. **Column summaries.** The table's column means (0.1019, 0.3340, 0.5106, 2.8509, 1.5256, 1.0305) and SEs differ from the round constants of the replay, as a 14-value sample from those constants would.
2. **Round constants.** A least-squares fit of each column on its 14 standard-normal draws gives intercepts 0.110000000, 0.330000000, 0.460000000, 2.880000000, 1.450000000, 1.170000000 and slopes/√14 of 0.060000000, 0.090000000, 0.060000000, 0.490000000, 0.200000000, 0.180000000.
3. **The paper's *t*-tests (Results 3.2).** Recomputed as one-tailed paired *t*-tests on the table:
   - MSE, ResNet-50 vs linear: t = 5.684, d = 1.519 (paper: 5.68, 1.52).
   - MSE, RF vs linear: t = 3.841, d = 1.027 (paper: 3.83, 1.02), one unit off in the last digit of both.
   - MSE, ResNet-50 vs RF: t = 2.378, p = 0.0167, d = 0.636 (paper: 2.38, 0.017, 0.64).
   - Correlations on the raw values give t = 6.727, 2.663 and 2.320 (paper: 5.30, 2.66, 2.09). After a Fisher *z* transform (atanh) they give t = 5.308, d = 1.419; t = 2.661, d = 0.711; t = 2.091, d = 0.559, matching all three reported t and d. The Methods do not mention a transform.
   - Two reported p values differ from those of the matching t: RF vs linear correlation, p = 0.0098 (paper 0.009); ResNet-50 vs RF correlation, p = 0.0283 (paper 0.033).
4. **Ranges.** Correlations run from −0.328 to 0.941, with 4 negative values, all in the linear column; MSE runs from 0.191 to 4.478. No value falls outside the possible range, so no clipping was needed.
5. **Printed precision.** 78 of 84 cells carry 9 decimals; the other 6 are 9-decimal values whose trailing zeros were dropped.
6. **Figure 5.** 6 of 6 bars and error bars equal the table's mean ± SE within the reading tolerance (table above).

## Not explained

- Nothing in Supplementary Table S1 is left unreproduced: all 84 cells are matched.
- The paper's Table 1 (polynomial fit indices) was screened with the same generator index and matched nothing.
- The MSE *t*-test for RF vs linear (3.83, d = 1.02) is one unit below the value recomputed from the table (3.841, 1.027). Two reported p values (0.009 and 0.033) do not equal the one-tailed p of the matching t statistics (0.0098 and 0.0283).
- The correlation tests match the table only after a Fisher *z* transform that the paper does not describe.

## Open checks

- Whether the authors' cross-validation code or outputs exist anywhere (none is linked in the article).
- Whether an earlier version of this work (a Kyoto University thesis or a conference paper) prints the per-participant results. None was searched for in this repository.
- The authors' related paper on facial thermal images (Tang, Sato, Kawanishi, *Sensors* 2025, 25, 5276; reference 17) was not examined.

## Technical notes

- `default_rng(42)` is NumPy's PCG64 generator; `normal(loc, scale, size)` is `loc + scale * standard_normal(size)` (ziggurat method), so the draws are positions 0–83 of the standard-normal stream.
- The replay kit under "Generator details" fits each block's constants from the data and reseeds for each block. Its fitted constants are not exactly round (for example 0.3367491737760905 for 0.09 × √14 = 0.33674916…), so it counts 68 of 82 values reproduced and sets two cells (C6, C11) aside as "held at the column's bound". With the exact constants, `replay.py` reproduces all 84 cells, C6 and C11 included; no value is clipped. The kit's note about the "legacy polar method" applies to `RandomState`, not to `default_rng`.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-spreadsheet screen, 2026-12-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'Correlation coefficient' | `rng = np.random.default_rng(42)`, then `rng.normal(0.1099999999, 0.2244994433, 14)` | — | 0–13 | 14 of 14 |
| F1B2 | , column 'Random forest' | `rng = np.random.default_rng(42)`, then `rng.normal(0.32999999626402016, 0.3367491737760905, 28)` | — | 14–27 | 2 of 12 |
| F1B3 | , column 'ResNet-50' | `rng = np.random.default_rng(42)`, then `rng.normal(0.46, 0.2244994431, 42)` | — | 28–41 | 14 of 14 |
| F1B4 | , column 'Mean squared error' | `rng = np.random.default_rng(42)`, then `rng.normal(2.8800000002397006, 1.833412119878223, 56)` | — | 42–55 | 12 of 14 |
| F1B5 | , column 'Random forest' | `rng = np.random.default_rng(42)`, then `rng.normal(1.4500000002906592, 0.7483314771638789, 70)` | — | 56–69 | 12 of 14 |
| F1B6 | , column 'ResNet-50' | `rng = np.random.default_rng(42)`, then `rng.normal(1.17, 0.6734983297, 84)` | — | 70–83 | 14 of 14 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `supplementary_table_s1.csv` | Supplementary Table S1 transcribed: 14 participants × 6 result columns |
| `replay.py` | regenerates all 84 cells with NumPy and compares them; writes `compare.csv` |
| `compare.csv` | published, generated and diff for every cell |
| `checks.py` | column summaries, the paper's *t*-tests recomputed, ranges, precision, Figure 5 comparison |
| `make_overlays.py` | reads Figure 5 from the article PDF (in `sources/`, not committed) and writes the overlay and `figure_comparison.csv` |
| `fetch_sources.py` | downloads the published PDF that the figure scripts read into `sources/` (public PMC Open Access copy, SHA-256 checked); the scripts call it themselves |
| `figure_comparison.csv` | Figure 5 bar and cap readings against the table's mean ± SE |
| `overlays/figure_5_overlay.png` | Figure 5 as published, and with the table's mean ± SE drawn on top |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py   # first downloads what it reads into sources/ (fetch_sources.py)
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "Our study was supported by funds from the Japan Science and Technology Agency under the Support for Pioneering Research Initiated by the Next Generation program, Grant Number JPMJSP2110."
