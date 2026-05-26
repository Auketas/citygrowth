# -*- coding: utf-8 -*-
import os
os.chdir("C:/Users/Auke/city_growth")

# =============================================================================
# STAGE 2: Urban growth predictor
# Given the urban mask (and Sentinel imagery) at time t, predict the urban
# mask at time t+n using a U-Net that learns spatial expansion patterns.
#
# Input channels per pixel:
#   - Urban mask at t                    (1 ch)
#   - Sentinel-2 bands at t              (4 or 5 ch, matching Stage 1 export)
#   - Distance to nearest urban pixel    (1 ch) — encodes boundary proximity
#
# Water and impassable terrain:
#   The Sentinel bands already carry spectral water signal (B3/B8 ~ NDWI), so
#   the model can learn that coastal/lake pixels never urbanise from their
#   reflectance alone.  The distance channel does NOT help with this — a coastal
#   city sits right on the water, so ocean pixels are close to the urban edge.
#   For a hard guarantee, supply data/static_mask.tif (1=buildable, 0=never
#   urban); it is applied after prediction in predict_year().
#
# Optional additional inputs (requires GEE re-export, see snippet below):
#   - Elevation / slope from SRTM        (1-2 ch) — explicit terrain constraint
#
# Output: predicted urban mask at t+n   (1 ch, sigmoid probability)
#
# Multi-horizon training:
#   HORIZONS controls which prediction gaps are trained.  A separate model is
#   saved for each horizon (stage_2_unet_n1.pt, stage_2_unet_n2.pt, …).
#   Comparing their validation metrics reveals which gap is most predictable.
# =============================================================================

# --- Optional: export elevation + slope from GEE (run once) ----------------
# import ee; ee.Initialize()
# aoi = ee.Geometry.Rectangle([36.70, -1.45, 37.10, -1.15])
# srtm = ee.Image("USGS/SRTMGL1_003")
# elevation = srtm.select("elevation").clip(aoi)
# slope = ee.Terrain.slope(srtm).clip(aoi)
# elev_slope = elevation.addBands(slope).rename(["elevation", "slope"])
# ee.batch.Export.image.toDrive(
#     image=elev_slope, description="elevation_slope", folder="Nairobi_Stage1",
#     fileNamePrefix="elevation_slope", region=aoi, scale=10,
#     crs="EPSG:4326", maxPixels=1e13
# ).start()
#
# Static mask: slope > 30 degrees or permanent water (JRC layer) -> never urban
# jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
# static_mask = slope.lt(30).And(jrc.lt(50).Or(jrc.unmask(0).eq(0)))
# Export static_mask similarly, then load as data/static_mask.tif
# ---------------------------------------------------------------------------

import glob
import numpy as np
import rasterio
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import distance_transform_edt
from pathlib import Path

DATA_DIR  = "data"
MODEL_DIR = "models"
RNG       = np.random.default_rng(42)


# =============================================================================
# Data loading
# =============================================================================

def available_years(data_dir):
    sentinel_years = {
        int(Path(f).stem.split("_")[1])
        for f in glob.glob(f"{data_dir}/sentinel_*.tif")
    }
    label_years = {
        int(Path(f).stem.split("_")[1])
        for f in glob.glob(f"{data_dir}/labels_*.tif")
    }
    return sorted(sentinel_years & label_years)


def load_tif(path):
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
    return data  # (bands, H, W)


def normalize_bands(arr):
    """Z-score normalize each band independently, ignoring NaNs."""
    out = arr.copy()
    for b in range(arr.shape[0]):
        mean = np.nanmean(arr[b])
        std  = np.nanstd(arr[b]) + 1e-6
        out[b] = (arr[b] - mean) / std
    return out


def distance_to_urban(urban_mask):
    """
    Euclidean distance (pixels) from each non-urban pixel to the nearest urban
    pixel, clipped to [0, 100] and normalised to [0, 1].
    Urban pixels themselves get distance 0.
    """
    binary = (urban_mask > 0.5).astype(np.uint8)
    dist   = distance_transform_edt(1 - binary).astype(np.float32)
    return np.clip(dist, 0, 100) / 100.0  # (H, W)


def build_input(sentinel, urban_mask):
    """
    Assemble the full input tensor for one time step.
    sentinel:   (B, H, W) raw Sentinel-2 bands
    urban_mask: (H, W)    binary urban/non-urban
    Returns:    (C, H, W) where C = 1 + B + 1
    """
    sentinel_norm = normalize_bands(sentinel)
    dist          = distance_to_urban(urban_mask)[np.newaxis]  # (1, H, W)
    mask_ch       = urban_mask[np.newaxis]                     # (1, H, W)
    x = np.concatenate([mask_ch, sentinel_norm, dist], axis=0)
    np.nan_to_num(x, copy=False, nan=0.0)
    return x


class UrbanGrowthDataset(Dataset):
    """
    Samples random patches from (input_t, label_t+n) image pairs.
    Each call to __getitem__ draws a fresh random crop, so effective
    dataset size = len(pairs) * patches_per_pair.
    """

    def __init__(self, data_dir, years, n_ahead=1, patch_size=256,
                 patches_per_pair=64, augment=True):
        self.data_dir        = Path(data_dir)
        self.patch_size      = patch_size
        self.patches_per_pair = patches_per_pair
        self.augment         = augment

        pairs = [(years[i], years[i + n_ahead]) for i in range(len(years) - n_ahead)]
        self.pairs = pairs

        # Pre-load all image pairs into RAM (8 years * 2 images is manageable)
        self.cache = {}
        for t, t_future in pairs:
            if t not in self.cache:
                sentinel   = load_tif(self.data_dir / f"sentinel_{t}.tif")
                urban_t    = (load_tif(self.data_dir / f"labels_{t}.tif")[0] == 6).astype(np.float32)
                self.cache[t] = build_input(sentinel, urban_t)  # (C, H, W)
            if t_future not in self.cache:
                label_raw = load_tif(self.data_dir / f"labels_{t_future}.tif")[0]
                self.cache[t_future] = (label_raw == 6).astype(np.float32)[np.newaxis]  # (1, H, W)

    def __len__(self):
        return len(self.pairs) * self.patches_per_pair

    def __getitem__(self, idx):
        pair_idx = idx // self.patches_per_pair
        t, t_future = self.pairs[pair_idx]

        x = self.cache[t]           # (C, H, W)
        y = self.cache[t_future]    # (1, H, W)

        # Random crop
        C, H, W = x.shape
        p = self.patch_size
        top  = RNG.integers(0, H - p) if H > p else 0
        left = RNG.integers(0, W - p) if W > p else 0
        x = x[:, top:top+p, left:left+p]
        y = y[:, top:top+p, left:left+p]

        # Augmentation: random horizontal/vertical flip
        if self.augment:
            if RNG.random() > 0.5:
                x = np.flip(x, axis=2).copy()
                y = np.flip(y, axis=2).copy()
            if RNG.random() > 0.5:
                x = np.flip(x, axis=1).copy()
                y = np.flip(y, axis=1).copy()

        return torch.from_numpy(x), torch.from_numpy(y)


# =============================================================================
# U-Net
# =============================================================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """
    Standard 4-level U-Net.
    in_channels: 1 (urban mask) + sentinel bands (4 or 5) + 1 (distance) = 6 or 7
    base_features: number of filters in the first encoder block (doubles each level)
    """

    def __init__(self, in_channels=6, base_features=32):
        super().__init__()
        f = base_features

        self.enc1 = ConvBlock(in_channels, f)
        self.enc2 = ConvBlock(f,    f * 2)
        self.enc3 = ConvBlock(f*2,  f * 4)
        self.enc4 = ConvBlock(f*4,  f * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(f*8, f*16)

        self.up4  = nn.ConvTranspose2d(f*16, f*8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(f*16, f*8)
        self.up3  = nn.ConvTranspose2d(f*8,  f*4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f*8,  f*4)
        self.up2  = nn.ConvTranspose2d(f*4,  f*2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f*4,  f*2)
        self.up1  = nn.ConvTranspose2d(f*2,  f,   kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f*2,  f)

        self.out = nn.Conv2d(f, 1, kernel_size=1)  # logits

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out(d1)  # raw logits; apply sigmoid for probabilities


# =============================================================================
# Training
# =============================================================================

# Which prediction horizons to train and compare.  Each gets its own model file.
# Fewer pairs are available at larger horizons (n=1: 7 pairs, n=3: 5 pairs).
HORIZONS         = [1, 2, 3]
PATCH_SIZE       = 256
PATCHES_PER_PAIR = 128  # patches sampled per image pair per epoch
BATCH_SIZE       = 8
EPOCHS           = 40
LR               = 1e-3
# Urban pixels are rare; upweight the positive class in BCE loss.
# Rough estimate: ~15% of pixels are urban -> ratio ~5-6; tune if needed.
POS_WEIGHT       = 6.0


def train_one_horizon(years, n_ahead, device, in_channels):
    """Train a U-Net for a single prediction horizon and return best val loss."""
    # Hold out the last 2 target years for validation.
    # Val pairs must start early enough to have a t+n_ahead target in the data.
    n_val       = 2
    train_years = years[:-(n_val)]
    # Val window: last (n_val + n_ahead) years so we can form n_val pairs at
    # the chosen horizon, e.g. n_ahead=2, n_val=2 -> last 4 years.
    val_years   = years[-(n_val + n_ahead):]

    train_pairs = [(train_years[i], train_years[i+n_ahead]) for i in range(len(train_years)-n_ahead)]
    val_pairs   = [(val_years[i],   val_years[i+n_ahead])   for i in range(len(val_years)-n_ahead)]
    print(f"  Train pairs: {train_pairs}")
    print(f"  Val pairs:   {val_pairs}")

    if not train_pairs or not val_pairs:
        print(f"  Skipping n={n_ahead}: not enough years to form both train and val pairs.")
        return None

    train_ds = UrbanGrowthDataset(DATA_DIR, train_years, n_ahead=n_ahead,
                                  patch_size=PATCH_SIZE,
                                  patches_per_pair=PATCHES_PER_PAIR, augment=True)
    val_ds   = UrbanGrowthDataset(DATA_DIR, val_years,   n_ahead=n_ahead,
                                  patch_size=PATCH_SIZE,
                                  patches_per_pair=32, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = UNet(in_channels=in_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT]).to(device))

    best_val_loss = float("inf")
    save_path     = f"{MODEL_DIR}/stage_2_unet_n{n_ahead}.pt"
    os.makedirs(MODEL_DIR, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item()

        train_loss /= len(train_loader)
        val_loss   /= len(val_loader)
        scheduler.step(val_loss)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            marker = "  <-- saved"

        print(f"  Epoch {epoch:3d}/{EPOCHS}  train: {train_loss:.4f}  val: {val_loss:.4f}{marker}")

    print(f"  Best val loss: {best_val_loss:.4f}  -> {save_path}\n")
    return best_val_loss


def train():
    years = available_years(DATA_DIR)
    print(f"Years available: {years}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Detect input channel count from data (4-band -> 6 channels, 5-band -> 7)
    dummy_ds    = UrbanGrowthDataset(DATA_DIR, years[:2], n_ahead=1, patches_per_pair=1)
    in_channels = dummy_ds[0][0].shape[0]
    del dummy_ds
    print(f"Input channels: {in_channels}  (urban mask + {in_channels-2} sentinel bands + dist)\n")

    results = {}
    for n_ahead in HORIZONS:
        if len(years) < n_ahead + 3:   # need train + val pairs
            print(f"Skipping n={n_ahead}: insufficient years ({len(years)} available)\n")
            continue
        print(f"{'='*60}")
        print(f"Training horizon n={n_ahead} year(s)")
        print(f"{'='*60}")
        best = train_one_horizon(years, n_ahead, device, in_channels)
        if best is not None:
            results[n_ahead] = best

    print("\n" + "="*60)
    print("Horizon comparison (best validation loss per model):")
    print("  Lower = model predictions match held-out labels better.")
    print("  Compare across horizons to find the most predictable gap.\n")
    for n, loss in sorted(results.items()):
        bar = "#" * int(loss * 40)
        print(f"  n={n}yr  {loss:.4f}  {bar}")
    print("="*60)


# =============================================================================
# Inference helper
# =============================================================================

def predict_year(model, sentinel_path, labels_path, device, static_mask_path=None):
    """
    Run a trained model on one year's imagery and return a probability map (H, W).
    Optionally apply a static mask (data/static_mask.tif) to zero out impossible cells.
    """
    sentinel   = load_tif(sentinel_path)
    urban_mask = (load_tif(labels_path)[0] == 6).astype(np.float32)
    x = build_input(sentinel, urban_mask)                   # (C, H, W)
    x_t = torch.from_numpy(x).unsqueeze(0).to(device)      # (1, C, H, W)

    model.eval()
    with torch.no_grad():
        logits = model(x_t)                                 # (1, 1, H, W)
    probs = torch.sigmoid(logits).squeeze().cpu().numpy()   # (H, W)

    if static_mask_path and Path(static_mask_path).exists():
        mask = load_tif(static_mask_path)[0]                # 1 = buildable, 0 = never urban
        probs *= (mask > 0.5).astype(np.float32)

    return probs


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    train()
    # To predict with a specific horizon model after training:
    #   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #   model  = UNet(in_channels=6).to(device)
    #   model.load_state_dict(torch.load("models/stage_2_unet_n2.pt", map_location=device))
    #   probs  = predict_year(model, "data/sentinel_2024.tif", "data/labels_2024.tif",
    #                         device, static_mask_path="data/static_mask.tif")
