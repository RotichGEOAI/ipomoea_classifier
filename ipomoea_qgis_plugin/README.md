# Ipomoea EO Classifier — QGIS Plugin (Phase 2 + Phase 3)

A QGIS dock-widget wrapper around the spectral-index + optional-texture +
Random Forest classification pipeline. Pick a raster and a training-points
layer already loaded in your QGIS project, choose which spectral indices
(and, optionally, texture/canopy-structure features) to use, click
**Train + Classify**, and get back a classified raster + a vectorized
GeoPackage of your target species with area statistics — without leaving QGIS.

**Targets QGIS 4.0.3 and above (Qt6).** QGIS 4.0 moved from Qt5 to Qt6,
which changed a few PyQGIS API details (`QAction` moved from `QtWidgets` to
`QtGui`; several enums became scoped, e.g. `Qt.DockWidgetArea.RightDockWidgetArea`
instead of the old flat `Qt.RightDockWidgetArea`). This plugin is written
against the QGIS 4/Qt6 API throughout — see the docstrings in
`plugin_main.py` and `dock_widget.py` for the specific changes, and QGIS's
own migration notes if you're porting other plugins:
https://github.com/qgis/QGIS/wiki/Plugin-migration-to-be-compatible-with-Qt5-and-Qt6

## What's actually been tested vs. what hasn't

Being direct about this: **the classification logic (`core/`) has been run
end-to-end and validated**, including with texture features enabled — 96-97%
cross-val accuracy on synthetic data, verified pixel-exact-identical
classification output across very different tile sizes (a real bug in an
earlier draft, where texture normalization and GLCM grid alignment weren't
tile-invariant, was found and fixed this way — see Phase 1's README for
details).

**The QGIS-specific UI code (`plugin_main.py`, `dock_widget.py`) has been
syntax-checked and carefully reviewed against the PyQGIS 4/Qt6 API, but
could not be launched inside actual QGIS**, because QGIS isn't installable
in this sandboxed environment (it's a desktop GIS application, not a pip
package). Real bugs were caught this way and fixed before you'd hit them —
a wrong dock-widget-area constant, GeoPackage multi-layer source-string
handling, and the Qt5→Qt6 enum scoping throughout — but UI-level issues that
only surface when Qt actually renders the widgets can't be fully ruled out
without running it inside QGIS itself. Please treat the first run as a test
run, and use QGIS's **Plugin Reloader** plugin to iterate quickly if
something needs adjusting.

## Installation

1. Locate your QGIS profile's plugin folder:
   - **Windows**: `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`
   - **macOS**: `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/`
   - **Linux**: `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/`

   (Yes, the folder is still named `QGIS3` even under a QGIS 4.x install —
   that's QGIS's own profile-directory naming, unrelated to your QGIS
   version. Or in QGIS: Settings → User Profiles → Open Active Profile
   Folder → `python/plugins/`.)

2. Unzip this plugin so you end up with:
   ```
   .../python/plugins/ipomoea_qgis_plugin/
       __init__.py
       metadata.txt
       plugin_main.py
       dock_widget.py
       icon.png
       core/
   ```

3. Install missing Python dependencies **into QGIS's own Python**, not your
   system Python. QGIS usually already ships `rasterio`/GDAL, but
   `scikit-learn`, `scikit-image`, `scipy`, `geopandas`, `shapely`, and
   `joblib` often need adding.

   ⚠️ **Naming gotcha**: the import name is `sklearn` but the package to
   *install* is `scikit-learn` — running `pip install sklearn` installs an
   unrelated decoy package on PyPI that does nothing but error and tell you
   to install `scikit-learn` instead. The plugin's own dependency check
   (below) always shows the correct install name.

   Find QGIS's interpreter first, via the QGIS Python Console
   (Plugins → Python Console):
   ```python
   import sys; print(sys.executable)
   ```
   Then, in a terminal:
   - **Windows (OSGeo4W Shell)**:
     ```
     py3_env
     python -m pip install scikit-learn scikit-image scipy geopandas shapely joblib
     ```
   - **Linux/macOS**, using the path `sys.executable` printed above:
     ```
     /path/to/that/python -m pip install scikit-learn scikit-image scipy geopandas shapely joblib
     ```

   Or just install from this plugin's `requirements.txt` against that same
   interpreter:
   ```
   /path/to/that/python -m pip install -r requirements.txt
   ```

4. Restart QGIS. Enable the plugin via Plugins → Manage and Install Plugins →
   Installed → check "Ipomoea EO Classifier".

   If dependencies are still missing, the plugin will tell you exactly which
   ones (by correct pip install name) when you click its toolbar icon,
   rather than failing silently.

## Using it

1. Load your Sentinel-2 (or similar) raster clip and your labeled training
   points layer into QGIS as you normally would.
2. Open the panel (toolbar icon or Plugins menu → Ipomoea EO Classifier).
3. Pick the raster, the points layer, and the attribute column holding your
   class labels.
4. Enter the exact target class value (e.g. `ipomoea`) as it appears in that
   column.
5. Adjust band order only if your raster isn't ordered Blue/Green/Red/RedEdge/NIR.
6. Pick which indices to compute as features (NDVI/NDRE/SAVI on by default).
7. **Optional (Phase 3)**: check any texture features (local std, local
   entropy, GLCM contrast/homogeneity) if your target species looks
   spectrally similar to co-occurring vegetation but has a different canopy
   structure. Leave all unchecked to run spectral-only, exactly like Phase 1.
8. Choose an output folder.
9. Click **Train + Classify**. Progress and a live status show in the panel;
   QGIS's UI stays responsive since this runs as a background task.
10. When done, results (accuracy, area summary, feature importances) appear
    in the panel, and — if "Add result layers to map" is checked — the
    classified raster and target-class polygons load directly into your project.

Check the feature importances in the results panel after a run with texture
enabled: if `local_std`/`glcm_contrast`/etc. rank low, texture isn't adding
much for your data and you can drop it to simplify and speed up future runs.

## Roadmap

Phase 3 (texture features) is the practical answer to "spectral classifier
plateaus on real data" for point-labeled training data. If it's still not
enough — likely only if your target species is genuinely spectrally *and*
texturally indistinguishable from what it's confused with — the next step
is true object detection (YOLO/SAM), which needs a different, more
labor-intensive annotation workflow (bounding boxes or masks, not points).
See Phase 1's README, "If you still need true object detection," for what
that would concretely require before committing to it.
