"""
vectorize.py
------------
Converts the pixel-wise class_map produced by classify_raster() into
polygons, so results can be opened directly in QGIS/GIS software and
so the change-detection / area-estimate use case (the actual research
gap you flagged — qualitative county estimates vs. EO-based change
detection) has a concrete, defensible number attached to it.
"""

import numpy as np
import geopandas as gpd
from shapely.geometry import shape
import rasterio
from rasterio.features import shapes


def vectorize_class_map(
    class_map: np.ndarray,
    prob_map: np.ndarray,
    class_labels: list,
    transform,
    crs,
    target_class: str = None,
) -> gpd.GeoDataFrame:
    """
    Vectorize a class_map into polygons, one row per contiguous pixel
    region of a single class. Each polygon carries the class label and
    the mean model confidence within that region.

    Parameters
    ----------
    target_class : if given, only vectorize regions of this class
                    (e.g. "ipomoea") rather than every class present —
                    keeps the output layer focused on the species of interest.
    """
    records = []
    mask = class_map >= 0
    if target_class is not None:
        target_idx = class_labels.index(target_class)
        mask &= (class_map == target_idx)

    for geom, value in shapes(class_map.astype(np.int32), mask=mask, transform=transform):
        value = int(value)
        label = class_labels[value] if 0 <= value < len(class_labels) else "unknown"
        poly = shape(geom)
        records.append({"geometry": poly, "class": label, "class_code": value})

    if not records:
        return gpd.GeoDataFrame(columns=["geometry", "class", "class_code", "mean_confidence", "area_ha"], crs=crs)

    gdf = gpd.GeoDataFrame(records, crs=crs)

    # Attach mean confidence per polygon by re-sampling the prob_map under each polygon's pixels.
    # For a lean v1 this uses the polygon's representative point pixel value as a fast proxy;
    # swap for a full zonal-stats mean (rasterstats) if per-polygon confidence needs to be exact.
    confidences = []
    for geom in gdf.geometry:
        rp = geom.representative_point()
        row, col = rasterio.transform.rowcol(transform, rp.x, rp.y)
        row = min(max(row, 0), prob_map.shape[0] - 1)
        col = min(max(col, 0), prob_map.shape[1] - 1)
        confidences.append(float(prob_map[row, col]))
    gdf["mean_confidence"] = confidences

    # Area calculation requires a projected (metric) CRS. If the raster is in a
    # geographic CRS (degrees — common when scenes are clipped/exported by lat/lon
    # bounds in QGIS or GEE), auto-reproject a copy to the appropriate local UTM
    # zone just for the area math, then discard it — the returned gdf stays in
    # the original raster's CRS so it overlays correctly back in QGIS.
    if gdf.crs is not None and gdf.crs.is_geographic:
        utm_crs = gdf.estimate_utm_crs()
        areas_m2 = gdf.geometry.to_crs(utm_crs).area
        gdf["area_ha"] = areas_m2 / 10_000.0
    else:
        gdf["area_ha"] = gdf.geometry.area / 10_000.0

    return gdf


def summarize_area(gdf: gpd.GeoDataFrame) -> dict:
    """Quick area-by-class summary table, e.g. for the 'defensible EO-based
    area estimate' comparison against existing qualitative county figures."""
    if gdf.empty:
        return {}
    return (
        gdf.groupby("class")["area_ha"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"count": "n_polygons", "sum": "total_area_ha", "mean": "mean_polygon_area_ha"})
        .round(2)
        .to_dict(orient="index")
    )
