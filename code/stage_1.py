# -*- coding: utf-8 -*-
import os
os.chdir("C:/Users/Auke/city_growth")

# =============================================================================
# STAGE 1A: Export imagery via Google Earth Engine
# =============================================================================
# Run this section once to export all years, then download from Google Drive
# to data/ before running Stage 1B.
# Each year launches two async GEE batch tasks (sentinel + labels); monitor
# progress at https://code.earthengine.google.com/tasks
#
# import ee
# ee.Initialize()
#
# aoi = ee.Geometry.Rectangle([36.70, -1.45, 37.10, -1.15])
#
# def export_year(year):
#     start, end = f"{year}-01-01", f"{year}-12-31"
#     sentinel = (
#         ee.ImageCollection("COPERNICUS/S2")
#         .filterBounds(aoi).filterDate(start, end)
#         .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
#         .select(["B2", "B3", "B4", "B8"])
#         .median().clip(aoi)
#     )
#     labels = (
#         ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
#         .filterBounds(aoi).filterDate(start, end)
#         .select("label").mode().clip(aoi)
#     )
#     for img, name in [(sentinel, f"sentinel_{year}"), (labels, f"labels_{year}")]:
#         ee.batch.Export.image.toDrive(
#             image=img, description=name, folder="Nairobi_Stage1",
#             fileNamePrefix=name, region=aoi, scale=10,
#             crs="EPSG:4326", maxPixels=1e13
#         ).start()
#     print(f"Submitted export tasks for {year}")
#
# for year in range(2017, 2025):
#     export_year(year)

# =============================================================================
# STAGE 1B: Urban classifier — identifies built-up pixels from Sentinel-2
# =============================================================================

import glob
import numpy as np
import rasterio
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = "data"
SAMPLES_PER_CLASS = 50_000
RNG = np.random.default_rng(42)


def available_years(data_dir):
    """Return sorted years for which both sentinel and labels files exist."""
    sentinel_years = {
        int(os.path.basename(f).split("_")[1].split(".")[0])
        for f in glob.glob(f"{data_dir}/sentinel_*.tif")
    }
    label_years = {
        int(os.path.basename(f).split("_")[1].split(".")[0])
        for f in glob.glob(f"{data_dir}/labels_*.tif")
    }
    return sorted(sentinel_years & label_years)


def normalize_image(X):
    mean = np.nanmean(X, axis=(0, 1), keepdims=True)
    std  = np.nanstd(X,  axis=(0, 1), keepdims=True) + 1e-6
    return (X - mean) / std


def load_year(year):
    with rasterio.open(f"{DATA_DIR}/sentinel_{year}.tif") as src:
        X = src.read().transpose(1, 2, 0).astype(np.float32)
    with rasterio.open(f"{DATA_DIR}/labels_{year}.tif") as src:
        y = src.read(1).astype(np.uint8)
    assert X.shape[:2] == y.shape, f"Shape mismatch for year {year}"
    X = normalize_image(X)
    y = (y == 6).astype(np.uint8)  # Dynamic World class 6 = built-up
    valid = ~np.isnan(X).any(axis=-1)
    return X, y, valid


def sample_balanced(X, y, valid, n_per_class):
    X_flat = X.reshape(-1, X.shape[-1])
    y_flat = y.reshape(-1)
    v_flat = valid.reshape(-1)
    idx_urban    = np.where((y_flat == 1) & v_flat)[0]
    idx_nonurban = np.where((y_flat == 0) & v_flat)[0]
    sel = np.concatenate([
        RNG.choice(idx_urban,    min(n_per_class, len(idx_urban)),    replace=False),
        RNG.choice(idx_nonurban, min(n_per_class, len(idx_nonurban)), replace=False),
    ])
    return X_flat[sel], y_flat[sel]


years = available_years(DATA_DIR)
if len(years) < 2:
    raise RuntimeError(f"Need at least 2 years of data in {DATA_DIR}/; found: {years}")

# Hold out the most recent year for evaluation
train_years = years[:-1]
test_year   = years[-1]
print(f"Years available: {years}")
print(f"Training on: {train_years}  |  Testing on: {test_year}\n")

# --- Build training set ---
X_parts, y_parts = [], []
for year in train_years:
    X, y, valid = load_year(year)
    Xs, ys = sample_balanced(X, y, valid, SAMPLES_PER_CLASS)
    print(f"{year}: {X.shape[0]}x{X.shape[1]} px — {valid.sum():,} valid — sampled {len(ys):,} ({ys.mean():.1%} urban)")
    X_parts.append(Xs)
    y_parts.append(ys)

X_train = np.concatenate(X_parts)
y_train = np.concatenate(y_parts)

# --- Test set ---
X_test, y_test, valid_test = load_year(test_year)
X_test_flat = X_test.reshape(-1, X_test.shape[-1])[valid_test.reshape(-1)]
y_test_flat = y_test.reshape(-1)[valid_test.reshape(-1)]
print(f"\n{test_year} (test): {X_test.shape[0]}x{X_test.shape[1]} px — {valid_test.sum():,} valid ({y_test_flat.mean():.1%} urban)")

# --- Train ---
print(f"\nTraining Random Forest on {len(y_train):,} samples...")
clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
clf.fit(X_train, y_train)

# --- Evaluate ---
print(f"\nEvaluating on held-out {test_year}:")
y_pred = clf.predict(X_test_flat)
print(classification_report(y_test_flat, y_pred, target_names=["non-urban", "urban"]))
print("Confusion matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test_flat, y_pred))

bands = ["B2 Blue", "B3 Green", "B4 Red", "B8 NIR"]
print("\nFeature importances:")
for band, imp in zip(bands, clf.feature_importances_):
    print(f"  {band}: {imp:.3f}")

# --- Save model ---
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/urban_classifier.pkl")
print("\nModel saved to models/urban_classifier.pkl")
