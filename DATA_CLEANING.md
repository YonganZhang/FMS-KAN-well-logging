# Data Cleaning & Data Availability

This document records the **objective, model-independent** quality control applied to the raw wireline logs before modeling, and the current availability of the de-identified study data. Every rule below was fixed **prior to** modeling and does not depend on any model's residuals (i.e. no result-driven cherry-picking).

## 1. Quality Control (applied to the restricted raw logs)

1. **Sentinel removal.** Tool sentinel values (`-9999`, and values `>= 99990`) are replaced with `NaN`. Depth samples lacking valid core acoustic/density curves (DTC, DTS, DEN) are dropped.
2. **Physical-range filtering.** Each target is bounded by its physical admissible range (e.g. SHMAX `> 0`, TOC `>= 0`, PERM `>= 0`); feature outliers are removed with an inter-quartile-range (IQR) rule.
3. **Placeholder-artifact removal (SHMAX).** Isolated values far below a well's main distribution — specifically `SHMAX < 0.4 x (per-well median)` — are removed as data-provider placeholders. This affected a short deep interval in **Well C**, where the recorded maximum horizontal stress collapses from ~135 MPa to ~8.5 MPa near 4386 m, which is physically impossible for in-situ stress and continuous depth. Removing this placeholder interval also eliminated an artifact-driven sensitivity of the random train/test split.

## 2. Current Data Availability (2026-11-02)

The current version does not include the study's four-well CSV dataset or its sample-level plotting CSVs. The four files under `data/WellA.csv` through `data/WellD.csv` and the 12 `depth,measured,predicted` files under `code/data_desensitized_v2/` have been removed from the current version. Neither the full dataset nor a 50% subset is supplied here.

Code, aggregate metrics (`code/perwell_all.csv`), manuscript files, and paper figures are retained. Data access requires the data provider's authorization; contact the corresponding author as described in the README.

The **original study dataset** contained the following rows, with wells relabeled Well A–D. These counts describe the study data, not files included in the current version; target columns have depth-dependent gaps.

| Well | Rows |
|------|-----:|
| Well A | 2,691 |
| Well B | 4,211 |
| Well C | 3,575 |
| Well D | 1,144 |
| **Total** | **11,621** |

## 3. Reproduction with Authorized Local Data

After obtaining authorization, place the four cleaned study tables locally at `data/WellA.csv` through `data/WellD.csv`, then run `python code/prepare_clean.py` before the modeling scripts. Run `code/finalize_pipeline.py` to generate the sample-level plotting CSVs locally before regenerating the figures. The data paths are excluded from version control.

The code and QC protocol remain available, but data-dependent reproduction cannot run without separately supplied data. Using a different dataset or subset does not establish reproduction of the paper's reported numerical results or figures. The raw-log cleaning stage additionally requires authorized access to the original LAS files.
