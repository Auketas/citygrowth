# Stage 1 Urban Classifier

**Model:** Random Forest (200 trees, `sklearn`)  
**Task:** Binary classification of Sentinel-2 pixels as urban (built-up) or non-urban  
**Saved model:** `urban_classifier.pkl`

## Training setup

- **Input features:** 4 Sentinel-2 bands — B2 (Blue), B3 (Green), B4 (Red), B8 (NIR), z-score normalised per image, plus derived indices NDVI and NDWI
- **Labels:** Dynamic World V1 class 6 (built-up) = urban, all other classes = non-urban
- **AOI:** Nairobi, Kenya — bounding box [36.70, -1.45, 37.10, -1.15]
- **Resolution:** 10 m/px (Sentinel-2 native, GEE export `scale=10`)
- **Training years:** 2017–2023 — 100,000 balanced samples per year (50k urban / 50k non-urban) → 700,000 total
- **Test year:** 2024 (temporal holdout, ~14.9M pixels, 47.8% urban)

## Results

| Metric | Non-urban | Urban | Overall |
|---|---|---|---|
| Precision | 0.68 | 0.65 | — |
| Recall | 0.68 | 0.66 | — |
| F1 | 0.68 | 0.65 | — |
| **Accuracy** | — | — | **67%** |

**Confusion matrix** (rows = actual, cols = predicted):

|  | Predicted non-urban | Predicted urban |
|---|---|---|
| Actual non-urban | 5,271,180 | 2,502,310 |
| Actual urban | 2,437,066 | 4,670,258 |

**Feature importances:**

| Feature | Importance |
|---|---|
| NDVI | 0.186 |
| NDWI | 0.176 |
| B2 Blue | 0.163 |
| B4 Red | 0.161 |
| B3 Green | 0.158 |
| B8 NIR | 0.156 |

## Notes

- NDVI and NDWI are the two most informative features, confirming that spectral indices add signal beyond the raw bands. Adding them improved accuracy from 65% → 67% and reduced class bias (recall is now 0.68/0.66 vs 0.62/0.68 previously).
- True NDBI (built-up index) requires SWIR (B11), which is not in the current GEE export. Re-exporting with B11 added to the `select()` call would unlock this and likely improve further.
- 67% on full 10 m resolution data against an unseen future year (2024) is a reasonable baseline for a spectral-only per-pixel model. The Dynamic World labels used as ground truth are themselves imperfect (also a classifier), so some apparent errors may be Dynamic World mistakes rather than model errors.
- The most impactful next step for accuracy would be a patch-based CNN, which can learn spatial texture patterns (road grids, building density) invisible to per-pixel classifiers.

## Version history

| Version | Accuracy | Notes |
|---|---|---|
| v1 (low-res) | 88% | Trained/tested on ~440 m/px data — not comparable |
| v2 (4 bands) | 65% | All years at 10 m/px, raw bands only |
| v3 (+ NDVI/NDWI) | 67% | Added spectral indices |
