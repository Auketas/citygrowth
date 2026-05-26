# Stage 2: Urban Growth Predictor

Predicts where a city will expand by learning spatial patterns from a time series of annual urban masks derived from Sentinel-2 imagery (Dynamic World labels, 2017–2024).

## Why a CNN (U-Net)?

Whether a non-urban pixel will urbanise depends heavily on its spatial context — proximity to the existing city edge, nearby roads, terrain. A pixel-wise classifier operating on single pixels cannot capture this. A U-Net is an encoder-decoder with skip connections: the encoder builds up progressively wider spatial context (from 3×3 local patches down to city-scale patterns), and the skip connections allow the decoder to combine that broad context with fine-grained boundary detail when making per-pixel predictions.

## Input channels

Each input stack at time *t* contains:

| Channel | Description |
|---|---|
| Urban mask | Binary built-up / non-built-up from Dynamic World (class 6) |
| Sentinel-2 bands | B2, B3, B4, B8 (+ B11 if exported), z-score normalised per band |
| Distance to boundary | Euclidean distance (pixels) to nearest urban pixel, clipped to 100 and normalised to [0, 1] |

Optional (requires re-export from GEE, see commented snippet in `stage_2.py`):

| Channel | Description |
|---|---|
| Elevation | SRTM 10 m — explicit terrain height |
| Slope | Derived from SRTM — steeper slopes suppress urbanisation |

## Handling water and impassable terrain

**The distance-to-boundary channel does not help here.** A coastal city sits right next to the ocean, so water pixels can be very close to the urban edge — proximity tells the model nothing about whether a pixel is buildable.

What does help:

- **Sentinel spectral bands** — water has a very distinctive spectral signature (low NIR reflectance, positive NDWI from B3/B8). The model can learn from reflectance alone that ocean or lake pixels never flip to urban. This works for any city regardless of location.
- **Elevation/slope channels** — explicitly encode that steep terrain is not buildable. More reliable than hoping the spectral pattern of a forested hillside generalises.
- **Static mask (`data/static_mask.tif`)** — a hard post-prediction constraint. Pixels where the mask is 0 (permanent water from JRC Global Surface Water, slope > 30°) are zeroed out regardless of model output. This is the most robust guarantee for truly impossible locations. See the GEE export snippet in `stage_2.py` to generate it.

## Multi-horizon training

A separate model is trained for each prediction gap in `HORIZONS = [1, 2, 3]` (years). Each is saved as `models/stage_2_unet_n{n}.pt`.

**Why separate models rather than one model?**
The spatial patterns differ by horizon. One-year growth is incremental boundary creep; three-year growth involves larger structural jumps that tend to follow roads or fill in between existing clusters. A single model trying to serve both horizons is optimising a mixed objective. Separate models also make it straightforward to compare which horizon is most predictable.

**Which horizon is easiest to predict?**
This is an empirical question worth testing. A plausible hypothesis:

- *n = 1 year* — change is incremental and small in absolute area. The signal-to-noise ratio may be low, partly because Dynamic World's own label uncertainty can cause single pixels to flicker between classes across years without any real change on the ground.
- *n = 2–3 years* — enough cumulative change for clear spatial patterns to emerge, while the city's overall structure hasn't shifted so drastically that early-period training examples become unrepresentative of later ones.
- *n = 4–5 years* — noisier due to unmodelled shocks (infrastructure projects, policy changes, economic shifts) that the model has no input signal for.

After training, the script prints a comparison table of best validation loss per horizon. Note that BCE loss is not directly comparable across horizons (a longer horizon produces more changed pixels, shifting the baseline loss). For a fair comparison, evaluate each model's **F1 score on newly-urbanised pixels specifically** — this normalises for how much actually changed and puts all horizons on the same scale.

## Data splits

Training always uses earlier pairs, validation uses the last 2 pairs at each horizon. Example for n = 2:

```
Train: (2017→2019), (2018→2020), (2019→2021), (2020→2022)
Val:   (2021→2023), (2022→2024)
```

No future data leaks into training at any horizon.

## Class imbalance

Urban pixels are a small fraction of each image (roughly 15%). `BCEWithLogitsLoss` is used with `pos_weight = 6.0` to upweight the urban class during training. Adjust this based on the actual ratio in your data if results are skewed toward predicting non-urban everywhere.

## Running

```bash
python code/stage_2.py
```

Trains all horizons in sequence and saves one model file per horizon. To predict on new data after training:

```python
from code.stage_2 import UNet, predict_year
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = UNet(in_channels=6).to(device)
model.load_state_dict(torch.load("models/stage_2_unet_n2.pt", map_location=device))

probs = predict_year(
    model,
    sentinel_path="data/sentinel_2024.tif",
    labels_path="data/labels_2024.tif",
    device=device,
    static_mask_path="data/static_mask.tif"   # optional but recommended
)
# probs is a (H, W) float32 array of urbanisation probability
```

## Potential next steps

- **Elevation/slope channels** — re-export from GEE using the snippet in `stage_2.py`; likely the highest-value improvement for generalisability to other cities
- **Additional macro variables** — city-level population or GDP growth as a scalar input to the bottleneck layer, encoding how fast the city is expected to grow overall (not where)
- **Autoregressive chaining** — apply the n=1 model repeatedly to project further into the future than the training data allows; note that prediction errors accumulate
- **Multi-city training** — adding a second city would substantially increase training data and force the model to learn patterns that generalise beyond Nairobi's specific geography
