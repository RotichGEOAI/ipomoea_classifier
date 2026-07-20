"""
raster_io.py
------------
Thin wrapper around rasterio for reading a multiband scene and exposing
bands by semantic name (blue/green/red/red_edge/nir) rather than raw index,
so the rest of the pipeline doesn't need to know which sensor produced the file.

Configure BAND_MAP per-sensor. Defaults assume a Sentinel-2 L2A stack ordered
[B2, B3, B4, B5, B8] (Blue, Green, Red, Red Edge, NIR) — a common way to
export a 5-band AOI clip from SNAP, GEE, or Sentinel Hub. Adjust --band-order
on the CLI if your stack differs.
"""

from dataclasses import dataclass
import numpy as np
import rasterio
from rasterio.windows import Window


# Default 1-based band positions for a 5-band Blue/Green/Red/RedEdge/NIR stack
DEFAULT_BAND_ORDER = {
    "blue": 1,
    "green": 2,
    "red": 3,
    "red_edge": 4,
    "nir": 5,
}


@dataclass
class RasterStack:
    path: str
    band_order: dict
    profile: dict
    transform: object
    crs: object
    width: int
    height: int

    def read_bands(self, window: Window = None, boundless: bool = False, fill_value: float = 0.0) -> dict:
        """
        Read the configured bands into a dict of name -> 2D float32 array.

        boundless=True lets `window` extend past the raster's actual extent
        (filled with fill_value) — used when buffering a tile read by a
        texture-feature margin so windows near the tile edge aren't computed
        on truncated data. Ignored when window=None (a full-scene read can't
        extend past its own bounds).
        """
        with rasterio.open(self.path) as src:
            out = {}
            for name, idx in self.band_order.items():
                if boundless and window is not None:
                    arr = src.read(idx, window=window, boundless=True, fill_value=fill_value).astype(np.float32)
                else:
                    arr = src.read(idx, window=window).astype(np.float32)
                out[name] = arr
            return out

    def read_all_as_array(self, window: Window = None) -> np.ndarray:
        """Read all configured bands stacked as (n_bands, H, W), in a fixed name order."""
        bands = self.read_bands(window=window)
        names = sorted(bands.keys())
        return np.stack([bands[n] for n in names], axis=0), names


def open_stack(path: str, band_order: dict = None) -> RasterStack:
    """
    Open a raster and return a RasterStack descriptor (does not keep the file
    handle open — each read re-opens, which is safer for windowed/tiled reads
    on large scenes).
    """
    band_order = band_order or DEFAULT_BAND_ORDER
    with rasterio.open(path) as src:
        if max(band_order.values()) > src.count:
            raise ValueError(
                f"Raster has {src.count} bands but band_order references band "
                f"{max(band_order.values())}. Check --band-order."
            )
        return RasterStack(
            path=path,
            band_order=band_order,
            profile=src.profile,
            transform=src.transform,
            crs=src.crs,
            width=src.width,
            height=src.height,
        )


def parse_band_order(spec: str) -> dict:
    """
    Parse a CLI band-order spec like 'blue=1,green=2,red=3,red_edge=4,nir=5'
    into a dict. Silently trims whitespace.
    """
    out = {}
    for pair in spec.split(","):
        k, v = pair.split("=")
        out[k.strip().lower()] = int(v.strip())
    return out


def compute_percentile_range(stack: RasterStack, band_name: str, low_pct: float = 2, high_pct: float = 98) -> tuple:
    """
    Compute a fixed (lo, hi) percentile range for one band, from a single
    whole-raster read. Required for texture features (local_entropy,
    glcm_*) to normalize consistently between training-time sampling and
    tiled inference — see texture.py's module docstring for why this must
    be computed once and reused everywhere, rather than recomputed per-tile.
    """
    bands = stack.read_bands()
    band = bands[band_name]
    lo, hi = float(np.percentile(band, low_pct)), float(np.percentile(band, high_pct))
    if hi <= lo:
        hi = lo + 1e-6
    return (lo, hi)
