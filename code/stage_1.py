# -*- coding: utf-8 -*-
"""
Created on Wed Oct  1 16:42:55 2025

@author: Auke
"""
import os
os.chdir("C:/Users/Auke/city_growth")

import ee
ee.Initialize()

# -------------------------------
# 1. Define area of interest (Nairobi)
# -------------------------------
aoi = ee.Geometry.Rectangle([36.70, -1.45, 37.10, -1.15])

# -------------------------------
# 2. Choose year
# -------------------------------
year = 2016

start = f"{year}-01-01"
end   = f"{year}-12-31"

# -------------------------------
# 3. Load Sentinel-2 imagery
# -------------------------------
sentinel = (
    ee.ImageCollection("COPERNICUS/S2")
    .filterBounds(aoi)
    .filterDate(start, end)
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    # IMPORTANT: select bands BEFORE median
    .select(["B2", "B3", "B4", "B8"])
    .median()
    .clip(aoi)
)


# -------------------------------
# 4. Load Dynamic World labels
# -------------------------------
dynamic_world = (
    ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    .filterBounds(aoi)
    .filterDate(start, end)
    .select("label")
    .mode()  # Most frequent class
    .clip(aoi)
)

# -------------------------------
# 5. Export Sentinel-2 imagery
# -------------------------------
task = ee.batch.Export.image.toDrive(
    image=sentinel,
    description="Sentinel_2016",
    folder="Nairobi_Stage1",
    fileNamePrefix="sentinel_2016",
    region=aoi,
    scale=10,
    crs="EPSG:4326",
    maxPixels=1e13
)

task.start()
print(task.status())


# -------------------------------
# 6. Export Dynamic World labels
# -------------------------------
ee.batch.Export.image.toDrive(
    image=dynamic_world,
    description="DW_2020",
    folder="Nairobi_Stage1",
    fileNamePrefix="labels_2020",
    region=aoi,
    scale=10,
    crs="EPSG:4326",
    maxPixels=1e13
).start()


import rasterio
import numpy as np

# -------------------------------
# Load Sentinel-2 imagery
# -------------------------------
with rasterio.open("data/sentinel_2018.tif") as src:
    # RasterIO reads as (bands, height, width)
    X = src.read().transpose(1, 2, 0)

# Normalize reflectance (important!)
X = X.astype(np.float32) / 10000.0

# -------------------------------
# Load Dynamic World labels
# -------------------------------
with rasterio.open("data/labels_2018.tif") as src:
    y = src.read(1)

# -------------------------------
# Convert to binary urban mask
# -------------------------------
# Dynamic World built-up class = 6
y = (y == 6).astype(np.uint8)

print("Image shape:", X.shape)   # (H, W, 4)
print("Label shape:", y.shape)   # (H, W)


import rasterio
import numpy as np

def normalize_image(X):
    """
    Per-image normalization (channel-wise).
    This removes scale differences between S2 and S2-SR.
    """
    mean = X.mean(axis=(0, 1), keepdims=True)
    std = X.std(axis=(0, 1), keepdims=True) + 1e-6
    return (X - mean) / std


def load_year(year, base_dir="."):
    """
    Load and normalize Sentinel imagery and labels for a given year.

    Returns:
        X: (H, W, C) float32, normalized
        y: (H, W) uint8
    """

    img_path = f"{base_dir}/sentinel_{year}.tif"
    lbl_path = f"{base_dir}/labels_{year}.tif"

    # --- Load imagery ---
    with rasterio.open(img_path) as src:
        X = src.read().transpose(1, 2, 0).astype(np.float32)

    # --- Normalize BEFORE mixing years ---
    X = normalize_image(X)

    # --- Load labels ---
    with rasterio.open(lbl_path) as src:
        y = src.read(1).astype(np.uint8)

    # --- Safety check ---
    assert X.shape[:2] == y.shape, f"Shape mismatch for year {year}"

    return X, y


years = [2016, 2018, 2020]

X_all = []
y_all = []

for year in years:
    print(f"Loading and normalizing {year}...")
    X_year, y_year = load_year(year)
    X_all.append(X_year)
    y_all.append(y_year)

# Concatenate AFTER normalization
X = np.concatenate(X_all, axis=0)
y = np.concatenate(y_all, axis=0)






