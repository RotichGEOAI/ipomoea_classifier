# Ipomoea EO Classifier — Phase 1 + Phase 3

A standalone Python pipeline for detecting invasive *Ipomoea* (or any target
species) in Sentinel-2 or similarly-banded imagery, using spectral indices,
optional texture/canopy-structure features, and Random Forest classification.

- **Phase 1** — spectral index + Random Forest classification, no GPU needed
- **Phase 2** — QGIS plugin wrapper (dock widget, layer picker, run button) —
  see `../ipomoea_qgis_plugin/`
- **Phase 3 (this)** — optional texture/canopy-structure features, for when
  the target species looks spectrally similar to co-occurring vegetation but
  differs structurally

## Why Random Forest, not deep learning

With a realistic training set for one county — tens to low hundreds of
GPS-collected ground-truth points — a Random Forest trained on spectral +
texture features is far less prone to overfitting than a CNN, needs no GPU,
and trains in seconds.

## Why texture features instead of YOLO/SAM for Phase 3

YOLO and SAM need bounding-box or segmentation-mask labeled training data —
a fundamentally different (and much more labor-intensive) annotation
workflow than the point labels this pipeline uses. Texture features
(local standard deviation, local entropy, GLCM contrast/homogeneity) are
the practical next step when spectral indices alone plateau: they capture
canopy structure (a dense tangled thicket vs. an open single-layer shrub),
which is often exactly what separates two species with similar greenness.
If Random Forest + texture still plateaus on real data, that's the point to
invest in box/mask annotation and a proper YOLO fine-tune instead — see
"If you still need true object detection" below for what that would require.

## Requirements

```bash
pip install -r requirements.txt
```

(rasterio, geopandas, shapely, scikit-learn, scikit-image, scipy, joblib, numpy)

## Inputs you need to provide

1. **A multiband raster** — a Sentinel-2 (or drone/other) clip covering your
   AOI. Default assumes bands are ordered Blue, Green, Red, Red-Edge, NIR
   (positions 1-5). If your export has a different order or extra bands
   (e.g. a full 12-band Sentinel-2 stack), pass `--band-order`:
   ```
   --band-order "blue=2,green=3,red=4,red_edge=5,nir=8"
   ```
2. **Labeled training points** — a GeoPackage/Shapefile/GeoJSON of points you
   collected (e.g. via GPS in the field, or by digitizing known Ipomoea
   stands against high-res basemap imagery in QGIS), with a column holding
   the class label. You need at least two classes: your target species and
   at least one contrasting class (other vegetation, bare soil, etc).

## Running it — spectral only (Phase 1)

```bash
python cli.py \
  --raster kajiado_sentinel2_clip.tif \
  --points training_points.gpkg \
  --label-field species \
  --target-class ipomoea \
  --indices ndvi ndre savi \
  --output-dir ./output
```

## Running it — with texture features (Phase 3)

```bash
python cli.py \
  --raster kajiado_sentinel2_clip.tif \
  --points training_points.gpkg \
  --label-field species \
  --target-class ipomoea \
  --indices ndvi ndre savi \
  --texture local_std local_entropy glcm_contrast \
  --texture-band nir \
  --output-dir ./output
```

Available `--texture` options: `local_std`, `local_entropy`,
`glcm_contrast`, `glcm_homogeneity`. Add any/all — check
`training_report.json`'s `feature_importances` afterward to see which ones
actually earned their place for your data; drop the ones that don't.

## Outputs

- `output/model.joblib` — trained classifier (reusable via `classify.load_model()`),
  self-describing: if texture features were used, their exact configuration
  (which features, which band, and the fixed normalization range) is stored
  alongside the model so re-loading it later can't silently drift from how
  it was trained.
- `output/training_report.json` — cross-validated accuracy, confusion matrix,
  and feature importances (which index/band/texture feature actually
  separates your species)
- `output/classified_raster.tif` — full-scene classification, all classes,
  for visual QA in QGIS
- `output/ipomoea_detections.gpkg` — vectorized polygons of just your target
  class, with per-polygon confidence and area in hectares
- `output/area_summary.json` — total/mean area by class, the number to set
  against existing qualitative county-level estimates

## Testing the pipeline without real imagery

`make_test_data.py` generates a small synthetic 5-band raster with two
embedded vegetation patches — one with added fine-grained texture, one
smoother, despite similar spectral response — purely to prove the code path
(including texture features) works before you point it at real Sentinel-2
data:

```bash
python make_test_data.py
python cli.py --raster sample_data/synthetic_scene.tif \
  --points sample_data/synthetic_points.gpkg \
  --label-field species --target-class ipomoea \
  --texture local_std local_entropy glcm_contrast \
  --output-dir sample_data/output
```

On this synthetic data, adding texture features raised cross-val accuracy
from 94.7% (spectral only) to 97.3%, with `local_std` and `glcm_contrast`
ranking among the top features by importance — confirming the texture code
is actually contributing signal, not just running without errors. This is
**not** a substitute for real ground-truth points — Ipomoea's actual
separability from co-occurring Kajiado rangeland vegetation, spectrally or
texturally, can only be validated on real data.

## Known limitations (honest, not marketing)

- Random Forest uses per-pixel (+ optional local-window texture) features —
  no long-range spatial context or object-level reasoning. Salt-and-pepper
  misclassification at class boundaries is expected; a majority filter or
  minimum-mapping-unit filter on the vector output is a reasonable next step
  if that's a problem in practice.
- GLCM texture features (`glcm_contrast`, `glcm_homogeneity`) are computed on
  a coarse grid and upsampled (a standard tractability tradeoff — true
  per-pixel GLCM is too slow in pure Python for a full scene). This has been
  verified pixel-exact-identical across very different tile sizes (tested
  512px vs. 96px: zero mismatched pixels) — but pathologically small tile
  sizes (below the 15px GLCM window itself, e.g. 20px) can show a handful of
  boundary-adjacent discrepancies (~0.03% of pixels in testing). Not a
  concern at realistic tile sizes (512px default).
- `local_entropy` and `glcm_*` require a fixed normalization range computed
  once from the whole raster (`raster_io.compute_percentile_range`) and
  reused for both training and every classification tile — this is handled
  automatically by `cli.py`, but if you call the `core`/pipeline functions
  directly, make sure you pass the same `texture_value_range` everywhere
  rather than letting each call compute its own.
- Per-polygon confidence uses a representative-point sample of the
  probability surface, not a full zonal mean — fine for a quick read, but
  swap in `rasterstats.zonal_stats` if you need the precise mean confidence
  per polygon.
- Cloud/shadow masking is not included — mask your input raster (e.g. using
  the Sentinel-2 SCL band) before running this if your scene has cloud cover.

## If you still need true object detection (YOLO/SAM)

Only worth doing if Random Forest + texture plateaus on real data. What it
would actually require, being direct about the cost:

1. **Different training data.** Bounding boxes (YOLO) or segmentation masks
   (SAM/instance segmentation) around individual Ipomoea patches or plants —
   not point labels. Tools like CVAT or LabelImg/Labelme, drawn against
   high-resolution basemap or drone imagery. This is materially more
   annotation work per training example than a GPS point.
2. **A GPU** for practical training/inference throughput (CPU inference is
   possible but slow at scene scale).
3. **Pretrained weights** (Ultralytics YOLO, or Meta's Segment Anything) —
   multi-hundred-MB to multi-GB downloads, then fine-tuning on your
   annotated set.
4. A new pipeline stage between raster tiling and vectorization, since
   object detectors work on image tiles/crops rather than per-pixel feature
   vectors — different enough from this codebase's structure that it's
   better scoped as its own module than bolted onto `classify.py`.
