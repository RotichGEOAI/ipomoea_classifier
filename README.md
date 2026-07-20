# Ipomoea EO Classifier — Full Package (Phase 1 + Phase 2 + Phase 3)

Two things in this zip:

- **`phase1_standalone_pipeline/`** — the command-line pipeline, spectral
  indices + optional texture features + Random Forest. Tested, working, runs
  against any multiband raster + labeled points from a terminal. Good for
  batch processing, scripting, or testing accuracy against real imagery
  before touching QGIS at all.

- **`ipomoea_qgis_plugin/`** — a QGIS 4.0.3+ (Qt6) dock-widget plugin that
  wraps the same core classification logic (it shares the same `core/` code,
  copied in) so you can run it from inside QGIS: pick layers already in your
  project, click a button, get results back as map layers.

Each folder has its own README with full setup/usage instructions — start
with `ipomoea_qgis_plugin/README.md` if you want the QGIS panel, or
`phase1_standalone_pipeline/README.md` if you want the command-line version.

## What's new since Phase 2

- **Phase 3 texture features**: optional local standard deviation, local
  entropy, and GLCM contrast/homogeneity, for when your target species looks
  spectrally similar to co-occurring vegetation but has a different canopy
  structure. Off by default — check the boxes (QGIS panel) or pass
  `--texture` (CLI) to enable. On synthetic test data, adding texture raised
  cross-val accuracy from 94.7% to 97.3%.
- **QGIS 4.0.3+/Qt6 compatibility**: `QAction` moved to `QtGui`, and enums
  (`Qt.DockWidgetArea.*`, `QgsMapLayerProxyModel.Filter.*`, `QgsTask.Flag.*`,
  `Qgis.MessageLevel.*`) are used in their scoped Qt6 forms throughout.
- **Fixed a real dependency-naming bug**: the plugin's missing-dependency
  message now correctly tells you to `pip install scikit-learn`, not
  `pip install sklearn` (a decoy PyPI package that does nothing but error).
- **Fixed a real tile-invariance bug** caught during testing: texture
  normalization and the GLCM coarse-grid approximation weren't consistent
  across different classification tile sizes, which would have silently
  produced different results depending on `--tile-size`/internal defaults.
  Verified fixed — pixel-exact-identical output confirmed across tile sizes
  from 512px down to 96px on test data.

## Recommended order of operations

1. Get real Sentinel-2 imagery + real GPS/digitized training points for your
   Kajiado AOI.
2. Run `phase1_standalone_pipeline` from the command line first — faster to
   iterate on accuracy/band-order/index choices without QGIS in the loop.
   Start spectral-only; add `--texture` only if accuracy plateaus.
3. Once you're happy with accuracy, install `ipomoea_qgis_plugin` for the
   day-to-day QGIS workflow.
4. If accuracy still plateaus with texture features on real data, that's the
   signal to invest in bounding-box/mask annotation for a true YOLO/SAM
   object-detection approach — see `phase1_standalone_pipeline/README.md`'s
   "If you still need true object detection" section for what that
   concretely requires before committing to it.
