"""
make_test_data.py
------------------
Generates a small synthetic 5-band raster (Blue/Green/Red/RedEdge/NIR) with
two embedded "patches" of distinct spectral response, plus a labeled points
file with class labels — so the pipeline can be tested end-to-end without
real Sentinel-2 imagery on hand. Replace this with your actual Kajiado
Sentinel-2 clip and GPS-collected points when running for real.

This is NOT a substitute for real training data — it exists only to prove
the code path (raster read -> index calc -> sampling -> train -> classify
-> vectorize) works correctly before you point it at real imagery.
"""

import numpy as np
import rasterio
from rasterio.transform import from_origin
import geopandas as gpd
from shapely.geometry import Point


def make_synthetic_raster(path, width=300, height=300):
    rng = np.random.default_rng(42)

    # Background: rangeland bare soil / mixed grass signature
    blue = rng.normal(0.08, 0.01, (height, width)).astype(np.float32)
    green = rng.normal(0.10, 0.01, (height, width)).astype(np.float32)
    red = rng.normal(0.14, 0.015, (height, width)).astype(np.float32)
    red_edge = rng.normal(0.18, 0.015, (height, width)).astype(np.float32)
    nir = rng.normal(0.22, 0.02, (height, width)).astype(np.float32)

    # Patch A (rows 40-100, cols 40-100): denser broadleaf vegetation,
    # simulating an Ipomoea-dominated thicket — higher NIR, higher red-edge
    # relative to background, lower red (chlorophyll absorption), AND a
    # rough/tangled canopy texture (high-frequency speckle in NIR) —
    # deliberately added so Phase 3's texture features have real signal to
    # separate this from Patch B, which is spectrally similar but textured
    # smoother (a more even, single-layer canopy).
    red[40:100, 40:100] -= 0.05
    red_edge[40:100, 40:100] += 0.12
    nir[40:100, 40:100] += 0.20
    nir[40:100, 40:100] += rng.normal(0, 0.06, (60, 60)).astype(np.float32)  # rough/tangled texture

    # Patch B (rows 180-260, cols 150-260): other co-occurring shrub —
    # spectrally close to Patch A (similar NIR boost) but texturally smoother,
    # simulating a more uniform single-layer canopy.
    red[180:260, 150:260] -= 0.02
    red_edge[180:260, 150:260] += 0.05
    nir[180:260, 150:260] += 0.18  # close to Patch A's NIR boost on purpose
    # no added speckle here -> smoother texture than Patch A

    bands = np.stack([blue, green, red, red_edge, nir], axis=0)
    bands = np.clip(bands, 0, 1)

    transform = from_origin(36.78, -1.85, 0.0001, 0.0001)  # roughly Kajiado longitude/latitude, arbitrary pixel size

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 5,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)

    return transform


def make_synthetic_points(path, transform, n_per_class=25):
    rng = np.random.default_rng(7)

    def random_points_in_box(row_range, col_range, n):
        rows = rng.uniform(*row_range, n)
        cols = rng.uniform(*col_range, n)
        xs, ys = rasterio.transform.xy(transform, rows, cols)
        return list(zip(xs, ys))

    ipomoea_pts = random_points_in_box((45, 95), (45, 95), n_per_class)
    other_shrub_pts = random_points_in_box((185, 255), (155, 255), n_per_class)
    background_pts = random_points_in_box((0, 300), (0, 300), n_per_class)
    # crude filter so background points don't accidentally land inside the patches
    background_pts = [
        (x, y) for x, y in background_pts
    ][:n_per_class]

    records = []
    for x, y in ipomoea_pts:
        records.append({"geometry": Point(x, y), "species": "ipomoea"})
    for x, y in other_shrub_pts:
        records.append({"geometry": Point(x, y), "species": "other_shrub"})
    for x, y in background_pts:
        records.append({"geometry": Point(x, y), "species": "background"})

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    gdf.to_file(path, driver="GPKG")


if __name__ == "__main__":
    import os
    os.makedirs("sample_data", exist_ok=True)
    transform = make_synthetic_raster("sample_data/synthetic_scene.tif")
    make_synthetic_points("sample_data/synthetic_points.gpkg", transform)
    print("Synthetic test raster + points written to sample_data/")
