"""
indices.py
----------
Spectral index calculations for Sentinel-2 (or similarly-banded) imagery.

All functions take numpy arrays (float32, already read from raster bands)
and return a single-band float32 array. Division-by-zero is guarded with
np.errstate + nan_to_num so a masked/nodata pixel doesn't crash a whole tile.

Sentinel-2 L2A band reference (10m/20m bands most relevant here):
    B2  = Blue        (490 nm)
    B3  = Green       (560 nm)
    B4  = Red         (665 nm)
    B5  = Red Edge 1  (705 nm)
    B8  = NIR         (842 nm)
    B8A = Narrow NIR  (865 nm)
    B11 = SWIR1       (1610 nm)
"""

import numpy as np


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Elementwise division that turns 0/0 and x/0 into 0 instead of raising/NaN-propagating."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.true_divide(numerator, denominator)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index. Range -1..1. Higher = denser/greener canopy."""
    return _safe_divide(nir - red, nir + red)


def ndre(red_edge: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Red Edge. More sensitive to canopy chlorophyll/nitrogen
    than NDVI, and less prone to saturating over dense canopy — useful for separating
    species with similar greenness but different leaf structure."""
    return _safe_divide(nir - red_edge, nir + red_edge)


def savi(red: np.ndarray, nir: np.ndarray, L: float = 0.5) -> np.ndarray:
    """Soil-Adjusted Vegetation Index. L=0.5 is the standard soil-brightness correction
    factor, useful in the sparser rangeland canopy typical of Kajiado where bare soil
    strongly influences the raw NDVI signal."""
    return _safe_divide((nir - red) * (1 + L), (nir + red + L))


def evi(blue: np.ndarray, red: np.ndarray, nir: np.ndarray,
        G: float = 2.5, C1: float = 6.0, C2: float = 7.5, L: float = 1.0) -> np.ndarray:
    """Enhanced Vegetation Index. Corrects for atmospheric haze and canopy background,
    more stable than NDVI in high-biomass areas."""
    denominator = nir + C1 * red - C2 * blue + L
    return _safe_divide(G * (nir - red), denominator)


def gndvi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Green NDVI — sometimes more sensitive to chlorophyll concentration than red-based NDVI."""
    return _safe_divide(nir - green, nir + green)


# Registry mapping index name -> (function, required band keys in order)
# Band keys must match the keys used in raster_io.BAND_MAP
INDEX_REGISTRY = {
    "ndvi": (ndvi, ["red", "nir"]),
    "ndre": (ndre, ["red_edge", "nir"]),
    "savi": (savi, ["red", "nir"]),
    "evi": (evi, ["blue", "red", "nir"]),
    "gndvi": (gndvi, ["green", "nir"]),
}


def compute_index(name: str, bands: dict) -> np.ndarray:
    """
    Compute a named index given a dict of band_name -> np.ndarray.

    Parameters
    ----------
    name : one of INDEX_REGISTRY keys (case-insensitive)
    bands : dict with keys among {blue, green, red, red_edge, nir}

    Returns
    -------
    np.ndarray (float32), same shape as input bands
    """
    name = name.lower()
    if name not in INDEX_REGISTRY:
        raise ValueError(f"Unknown index '{name}'. Available: {list(INDEX_REGISTRY)}")
    func, required = INDEX_REGISTRY[name]
    missing = [b for b in required if b not in bands]
    if missing:
        raise ValueError(f"Index '{name}' requires bands {required}, missing: {missing}")
    args = [bands[b].astype(np.float32) for b in required]
    return func(*args).astype(np.float32)
