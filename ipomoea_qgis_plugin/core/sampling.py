"""
sampling.py
-----------
Extracts feature values (spectral indices + raw bands) at labeled point
locations, for training a classifier. Points come from a vector file
(GeoPackage/Shapefile/GeoJSON) with a class-label attribute column, e.g.
points you collected walking known Ipomoea stands with a GPS, plus
background/other-vegetation points for contrast.

The labeled-points file needs at minimum:
    geometry : Point, same or reprojectable CRS as the raster
    <label_field> : string or int class label (e.g. "ipomoea" / "other")
"""

import numpy as np
import geopandas as gpd
import rasterio

from .indices import compute_index, INDEX_REGISTRY
from .raster_io import RasterStack
from .texture import compute_texture


def extract_training_table(
    stack: RasterStack,
    points_path: str,
    label_field: str,
    index_names: list,
    layer: str = None,
    texture_names: list = None,
    texture_band: str = "nir",
    texture_value_range: tuple = None,
) -> "tuple[np.ndarray, np.ndarray, list]":
    """
    Sample the raster + computed indices (+ optional texture features) at
    each labeled point.

    Parameters
    ----------
    layer : optional layer name, for multi-layer GeoPackages. QGIS's
            QgsMapLayer.source() encodes this as "path|layername=foo" —
            callers reading a layer picked from the QGIS UI must parse that
            suffix out and pass it here rather than discarding it, or a
            multi-layer GeoPackage will silently sample the wrong layer.
    texture_names : optional list of texture feature names (see texture.py's
            TEXTURE_REGISTRY), computed on `texture_band` and added as
            extra feature columns alongside the spectral indices.
    texture_band : which band to compute texture on (default 'nir' — canopy
            structure differences typically show up most clearly there).
    texture_value_range : fixed (lo, hi) normalization bounds for texture
            features that need one (local_entropy, glcm_*). MUST be the
            same value passed to classify_raster() at inference time — see
            raster_io.compute_percentile_range() and texture.py's module
            docstring for why. If None, falls back to this raster read's
            own percentile, which is fine for a single whole-raster call
            like this one, but would NOT be safe if the same fallback
            happened independently per-tile during classification.

    Returns
    -------
    X : (n_samples, n_features) float32 array
    y : (n_samples,) label array (strings, as provided)
    feature_names : list of column names matching X's columns, in order
    """
    points = gpd.read_file(points_path, layer=layer)
    if label_field not in points.columns:
        raise ValueError(
            f"Label field '{label_field}' not found in {points_path}. "
            f"Available columns: {list(points.columns)}"
        )

    with rasterio.open(stack.path) as src:
        if points.crs != src.crs:
            points = points.to_crs(src.crs)
        # Drop points that fall outside the raster extent
        bounds = src.bounds
        in_extent = points.geometry.apply(
            lambda p: bounds.left <= p.x <= bounds.right and bounds.bottom <= p.y <= bounds.top
        )
        dropped = (~in_extent).sum()
        if dropped:
            print(f"[sampling] Warning: dropped {dropped} point(s) outside raster extent")
        points = points[in_extent]

        rows, cols = rasterio.transform.rowcol(
            src.transform, points.geometry.x.values, points.geometry.y.values
        )

    bands = stack.read_bands()
    rows = np.asarray(rows)
    cols = np.asarray(cols)

    # Clip to valid pixel range defensively (rounding can push a point onto the edge)
    rows = np.clip(rows, 0, stack.height - 1)
    cols = np.clip(cols, 0, stack.width - 1)

    feature_columns = {}
    for band_name, arr in bands.items():
        feature_columns[f"band_{band_name}"] = arr[rows, cols]

    for idx_name in index_names:
        idx_arr = compute_index(idx_name, bands)
        feature_columns[idx_name] = idx_arr[rows, cols]

    for tex_name in (texture_names or []):
        tex_arr = compute_texture(tex_name, bands[texture_band], value_range=texture_value_range)
        feature_columns[tex_name] = tex_arr[rows, cols]

    feature_names = sorted(feature_columns.keys())
    X = np.stack([feature_columns[name] for name in feature_names], axis=1).astype(np.float32)
    y = points[label_field].astype(str).values

    return X, y, feature_names
