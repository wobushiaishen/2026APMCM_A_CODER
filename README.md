# GeoFlood-Hengzhou

**Multi-Source Remote Sensing for Flood Inundation Mapping, Regional Risk Assessment and Emergency Evacuation Optimization**

Reference implementation for *2026 Asia and Pacific Mathematical Contest in Modeling — Problem A*

---

## Project Overview

This repository contains the full analytical pipeline developed for a county-scale flood disaster assessment in **Hengzhou City, Guangxi, China** (≈3,469 km², UTM Zone 49N). The pipeline links four stages of analysis into a single reproducible chain — from raw satellite pixels to a dispatchable evacuation plan.

**Headline results from the reference run**

| Quantity | Value |
|---|---|
| Segmentation Dice (Multi-Source Fusion) | **0.9019** |
| Relative area estimation error | **1.16 %** |
| Newly inundated area, Hengzhou | 98.41 km² |
| Population in assessed area | 904,717 |
| Population in high / very-high risk classes | 681,340 (75.31 %) |
| Total evacuation demand | 599,304 |
| Baseline (OSM-only) coverage | 1.67 % |
| Planned-scenario coverage | 36.21 % |

---

## Directory Structure

    .
    ├── code/                       # Source code and environment specification
    │   ├── pixi.toml               # Reproducible environment manifest
    │   ├── pixi.lock               # Environment lock file
    │   ├── stage1_dataset.py       # Preprocessing → 8-channel dataset builder
    │   ├── stage2_train.py         # U-Net + CBAM training, 5-model comparison
    │   ├── stage3_intensity.py     # Intensity classification + Monte-Carlo
    │   ├── stage4_hengzhou.py      # Hengzhou inference, 3 transfer schemes
    │   ├── stage5_assessment.py    # 6-indicator MCDA risk surface
    │   ├── stage5_assessment7in.py # 7-indicator MCDA (strictly matches Problem 4)
    │   ├── stage6_evacuation.py    # Dijkstra evacuation, dual-scenario
    │   ├── make_advanced_figures.py
    │   └── make_appendix_figures.py
    │
    ├── core_dataresult/            # Tabular results consumed by the paper
    │   ├── stage2_comparison_result.csv
    │   ├── stage3_sensitivity_stats.csv
    │   ├── stage4_area_decomposition.csv
    │   ├── stage4_method_comparison.csv
    │   ├── stage5_assessment_result.csv      
    │   ├── stage5_assumptions.json           # full parameter provenance
    │   ├── stage6_scenario_comparison.csv    
    │   └── stage6_shelter_planned.csv
    │
    ├── paper_figures/              # Publication-ready figures (PNG, 300 DPI)
    │   ├── fig1_stage2_model_compare.png
    │   ├── ... (Fig1 ~ Fig13)
    │   └── stage6_evacuation_map_planned.png
    │
    ├── Spatial_TIFs/               # Georeferenced raster outputs (EPSG:32649)
    │   ├── stage4_hengzhou_mask.tif          # 0 bg / 1 new water / 2 permanent
    │   └── stage5_risk_level.tif             # 1km, 1–5 risk classes
    │
    └── README.md

---

## Core Methods & Technical Highlights

### 1. Multi-source harmonization (Stage 1)
The three input modalities have incompatible units, dynamic ranges and noise models. Each channel is brought to a **zero-mean / unit-variance representation fitted only on the training split** to prevent data leakage.
- **SAR chain**: `raw DN → dB (10·log₁₀) → floor at −30 dB → despeckle → z-score`. (Lee filter with ENL=4 and BM3D with σ=2.5 are implemented and independently fitted).
- **Optical chain**: `raw DN → training-set min-max → [0, 1] → indices → z-score`. Channel order is R, G, B. Indices (NDWI, GLI, MNDWI) are computed before z-scoring.
- **Split integrity**: The 7:3 train/validation split is applied at the **whole-image level before cropping**.

### 2. The 8-channel fusion tensor
All downstream stages share one immutable channel definition:
1-3: Optical R, G, B; 4: SAR dB; 5: NDWI; 6: GLI; 7: MNDWI; 8: SAR texture mean (5×5).
Every channel is z-scored with parameters fitted on the training split alone.

### 3. Segmentation architecture (Stage 2)
- **Backbone**: U-Net with a CBAM block (channel + spatial) inserted at **every encoder skip connection**.
- **Two loss configurations**:
  - *Loss A* (baseline): weighted CE + Dice + Sobel boundary (1 : 0.5 : 0.5).
  - *Loss B* (improved): Tversky + Focal (1 : 0.5). Tversky with α=0.3, β=0.7 heavily penalizes false negatives.
- **Evaluation protocol**: Early stopping and model selection use **new-inundation Dice on fully stitched, post-processed full-image predictions**.
- **Post-processing**: `0.5 threshold → open/close → drop <10px → 1-px Gaussian → 0.5 threshold again → subtract permanent water`.

### 4. Intensity & Monte-Carlo (Stage 3)
- 100 × 100 px grid, intensity levels based on newly inundated share (<10%, 10-25%, 25-50%, ≥50%).
- Sensitivity quantified with **10,000 Monte-Carlo draws** per image. Area perturbed by `N(0, σ)` for σ ∈ {5%, 10%, 15%, 20%}. The level-migration rate is reported as a function of σ.

### 5. Cross-region transfer (Stage 4)
- **Scale-aware histogram matching**: S2 L2A mapped to reflectance, S1 GRD matched in dB domain. z-scoring uses **training-set statistics without refitting**.
- Three schemes: Direct transfer, Histogram matching, Pseudo-label fine-tuning (confident pixels `p>0.9` or `p<0.1`).

### 6. Multi-criteria risk assessment (Stage 5)
- 7 indicators on a 1km grid (inundation ratio, pop density, cropland/built-up ratio, flood depth, terrain lowness, flood intensity level).
- **Weighting**: Entropy weight and CRITIC computed independently, combined by arithmetic mean.
- **Consistency**: Self-implemented Spearman coefficient. TOPSIS-vs-VIKOR under combination weights shows `rho = 0.9809`.

### 7. Evacuation optimization (Stage 6)
- **Road-graph correction**: Sampled at 10m intervals. Segments in flood mask removed. Segments near flood boundary receive a ×3 congestion multiplier.
- **Routing**: Dijkstra run **from each shelter** (reverse formulation) to reduce computation.
- **Dual-scenario**: Baseline (OSM only) vs. Planned (OSM + 134 population-dense shelters).

---

## Data Sources & Acquisition
All external datasets used are openly accessible:
- **Post-disaster SAR**: Sentinel-1D (S1D) Level-1 GRDH (IW mode, 10m, VV/VH). ID: `S1D_IW_GRDH_1SDV_20260704T104923_...` (Acquired: 2026-07-04). Source: Copernicus Data Space Ecosystem.
- **Pre-disaster Optical**: Sentinel-2 (June 2026). Source: NCDC.
- **DEM**: 12.5m resolution. Source: NCDC.
- **Land Cover**: ESA WorldCover V2 (10m). Source: NCDC / ESA.
- **Population**: 100m constrained raster (WorldPop, R2025A, 2026 estimate). Source: WorldPop.
- **Road Network & POIs**: OpenStreetMap (OSM) via Geofabrik (ODbL License). Link: `http://download.geofabrik.de/asia/china/guangxi-latest-free.shp.zip`
- **Administrative Boundary**: Hengzhou City (Code: 450181) via Alibaba Cloud DataV.
- **Meteorological Background**: Historical hourly weather data from Station 59441. Source: Q-Weather. *(Data showed extreme rainfall up to 35.9 mm/h on July 6 that triggered the flood).*

---

## Environment & Execution Notes

### Reproducing the environment
The environment is pinned with [pixi](https://pixi.sh). From the repository root:

    pixi install
    pixi run python code/stage1_dataset.py
    # ... stage2 → stage6

### ⚠️ Paths must be edited before running
The scripts contain **local absolute paths of the form `C:\Users\...`** near the top of each file. Before executing, locate the `CONFIG` block at the top of each `stage*.py` and replace the paths.

### Deliberate dependency constraints (Design Decisions)
- **No `@` matrix multiplication**: On some Windows BLAS builds, `@` triggers a silent process termination.
- **`np.corrcoef` replaced**: Correlation matrix in CRITIC computed column-pair by column-pair.
- **No `scipy.stats.spearmanr`**: Replaced by `_my_spearman` (average ranks + centred Pearson).
- **`matplotlib` → `Pillow`**: Raster figures rendered directly, avoiding GUI backend issues.

### Provenance and auditability
Every stage writes a `stage{N}_assumptions.json` recording **all** default parameters, data-source versions, grid definitions, and an explicit `disagreements_with_plan` list.

---

## Known Limitations
- The 2026 Hengzhou event has no contemporaneous imagery; recent flood-season data are used as a proxy and flagged in `stage4_assumptions.json`.
- The OSM road network is treated as undirected.
- Shelter capacities are type-based engineering estimates. Planned shelters are **modelling assumptions**.
- Inundation depth is approximated as `local peak − DEM`.
- Risk level classification uses equal-frequency quantiles ("high risk" means relative to the study area).

---
*Released for academic and competition-review purposes.*