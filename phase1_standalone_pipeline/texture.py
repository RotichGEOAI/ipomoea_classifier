"""
texture.py
----------
Phase 3: texture/canopy-structure features, to complement the pure spectral
features from Phase 1 (indices.py). These matter specifically when a target
species and a co-occurring species have similar greenness/chlorophyll signal
(similar NDVI/NDRE) but different canopy structure — e.g. a dense tangled
vine thicket vs. an open shrub canopy, which look similar spectrally but very
different texturally.

Scope note: this is deliberately texture-based rather than YOLO/SAM object
detection. YOLO and SAM need bounding-box or segmentation-mask labeled
training data — a fundamentally different (and much more labor-intensive)
annotation workflow than the point labels this pipeline uses. If Random
Forest + texture still plateaus on real data, that's the point to invest in
box/mask annotation and a proper YOLO fine-tune — see the top-level README's
"If you still need Phase 3b" section for what that would require.

Two families of feature here:
  - local_std / local_entropy: fast, per-pixel, exact (no spatial approximation).
  - glcm_*: Gray-Level Co-occurrence Matrix properties (contrast, homogeneity).
    True per-pixel sliding-window GLCM is too slow in pure Python for a full
    scene (a graycomatrix call per pixel). Instead this computes GLCM on a
    coarse grid (every `step` pixels) and upsamples (nearest-neighbor) to
    full resolution — a standard tractability tradeoff in EO texture
    workflows. Coarser = faster but blockier; tune `step` to taste.

IMPORTANT — normalization must be fixed, not per-call:
Every function here first rescales the input band to a small integer range
(ubyte) before computing texture. If that rescaling is derived from
whatever data happens to be passed in (e.g. this tile's own percentiles),
the same real-world pixel gets a *different* feature value depending on
whether it was processed as part of a small tile or a large one, and
(more importantly) whether it was processed at training time (whole raster)
or inference time (individual tiles) — silently breaking the model's
learned decision boundary. Every function therefore takes an optional
`value_range=(lo, hi)`; callers running a tiled classification MUST compute
this once from the whole raster (see raster_io.compute_percentile_range)
and pass the *same* fixed range into every tile and into training-time
sampling, so normalization is identical everywhere.
"""

import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.filters.rank import entropy as _rank_entropy
from skimage.morphology import disk
from scipy.ndimage import uniform_filter


# Margin (px) to buffer tile reads by when texture features are requested,
# so windows near a tile's edge aren't computed on incomplete/zero-padded
# data. Covers the largest window used below (GLCM window=15 -> half-width
# 7), rounded up.
TEXTURE_MARGIN = 10

_GLCM_WINDOW = 15
_GLCM_STEP = 4
_GLCM_LEVELS = 16
_LOCAL_WINDOW = 5


def _normalize_to_ubyte(band: np.ndarray, levels: int = 256, value_range: tuple = None) -> np.ndarray:
    """
    Rescale a float band to 0..levels-1.

    If value_range=(lo, hi) is given, use that fixed range (required for
    tile-consistent / train-inference-consistent results). Otherwise falls
    back to this array's own 2nd/98th percentile — fine for a single
    whole-raster call (e.g. standalone exploration), but NOT safe to use
    independently per-tile during classification.
    """
    b = band.astype(np.float32)
    if value_range is not None:
        lo, hi = value_range
    else:
        lo, hi = np.percentile(b, 2), np.percentile(b, 98)
    if hi <= lo:
        hi = lo + 1e-6
    scaled = np.clip((b - lo) / (hi - lo), 0, 1) * (levels - 1)
    return scaled.astype(np.uint8)


def local_std(band: np.ndarray, window: int = _LOCAL_WINDOW) -> np.ndarray:
    """Local standard deviation — a fast, exact roughness/texture measure.
    Higher = more heterogeneous canopy in that neighborhood. Operates
    directly on the float band (no normalization needed — variance is
    scale-relative already), so this one has no tile-consistency concern."""
    b = band.astype(np.float32)
    mean = uniform_filter(b, size=window)
    mean_sq = uniform_filter(b * b, size=window)
    variance = np.clip(mean_sq - mean * mean, 0, None)
    return np.sqrt(variance).astype(np.float32)


def local_entropy(band: np.ndarray, window: int = _LOCAL_WINDOW, value_range: tuple = None) -> np.ndarray:
    """Local Shannon entropy — captures textural complexity/disorder,
    complementary to local_std (a smoothly-varying but high-amplitude
    signal can have high std but low entropy, and vice versa)."""
    ubyte = _normalize_to_ubyte(band, levels=256, value_range=value_range)
    radius = max(1, window // 2)
    ent = _rank_entropy(ubyte, disk(radius))
    return ent.astype(np.float32)


def glcm_feature_map(
    band: np.ndarray,
    prop: str,
    window: int = _GLCM_WINDOW,
    step: int = _GLCM_STEP,
    levels: int = _GLCM_LEVELS,
    value_range: tuple = None,
    origin: tuple = (0, 0),
) -> np.ndarray:
    """
    Block-based GLCM texture property, computed at a coarse grid and
    upsampled to full resolution. `prop` is any property graycoprops
    supports: 'contrast', 'dissimilarity', 'homogeneity', 'energy',
    'correlation', 'ASM'.

    origin : (row0, col0) — this array's top-left corner in *absolute*
        raster coordinates. The coarse sampling grid is phase-locked to
        absolute coordinates (positions where (abs_row - half) % step == 0)
        rather than to this array's own local (0,0), so the same real-world
        pixel lands on the same grid phase regardless of how the raster was
        tiled for classification. Without this, adjacent tiles compute GLCM
        at different absolute pixel offsets and the upsampled result doesn't
        line up at tile boundaries even though the underlying data is
        identical.
    """
    ubyte = _normalize_to_ubyte(band, levels=levels, value_range=value_range)
    h, w = band.shape
    half = window // 2
    row0, col0 = origin

    def phase_locked_positions(length, local_offset):
        # smallest local index >= half whose absolute position is a multiple of `step`
        first_abs = local_offset + half
        rem = first_abs % step
        start_local = half + ((step - rem) % step)
        positions = list(range(start_local, max(length - half, start_local + 1), step))
        return positions or [length // 2]

    row_positions = phase_locked_positions(h, row0)
    col_positions = phase_locked_positions(w, col0)

    coarse = np.zeros((len(row_positions), len(col_positions)), dtype=np.float32)
    for i, r in enumerate(row_positions):
        r0, r1 = max(r - half, 0), min(r + half + 1, h)
        for j, c in enumerate(col_positions):
            c0, c1 = max(c - half, 0), min(c + half + 1, w)
            patch = ubyte[r0:r1, c0:c1]
            if patch.size < 4:
                continue
            glcm = graycomatrix(
                patch, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                levels=levels, symmetric=True, normed=True,
            )
            coarse[i, j] = graycoprops(glcm, prop).mean()

    # Upsample by mapping each full-res pixel to its nearest coarse grid point
    # using ABSOLUTE position, not a per-tile zoom scale factor. A per-tile
    # zoom(coarse, local_size/coarse_size) rescales each tile's grid to fill
    # that tile's own extent — so even with phase-locked grid *positions*,
    # two differently-sized tiles would still assign different effective
    # "cell widths" to their grid points and could disagree at a shared
    # boundary. Indexing by rounded absolute distance from the first grid
    # point is a pure function of absolute pixel position, so it gives the
    # identical assignment for the same real-world pixel regardless of how
    # the raster was tiled.
    row_idx = np.clip(np.round((np.arange(h) - row_positions[0]) / step).astype(int), 0, len(row_positions) - 1)
    col_idx = np.clip(np.round((np.arange(w) - col_positions[0]) / step).astype(int), 0, len(col_positions) - 1)
    full = coarse[row_idx][:, col_idx]

    return full.astype(np.float32)


TEXTURE_REGISTRY = {
    "local_std": lambda band, **kw: local_std(band),
    "local_entropy": lambda band, **kw: local_entropy(band, value_range=kw.get("value_range")),
    "glcm_contrast": lambda band, **kw: glcm_feature_map(
        band, "contrast", value_range=kw.get("value_range"), origin=kw.get("origin", (0, 0))
    ),
    "glcm_homogeneity": lambda band, **kw: glcm_feature_map(
        band, "homogeneity", value_range=kw.get("value_range"), origin=kw.get("origin", (0, 0))
    ),
}

# Which texture features actually need a fixed normalization range to be
# tile/train-inference consistent — used by callers deciding whether it's
# worth computing compute_percentile_range() at all.
NORMALIZED_TEXTURE_FEATURES = {"local_entropy", "glcm_contrast", "glcm_homogeneity"}


def compute_texture(name: str, band: np.ndarray, value_range: tuple = None, origin: tuple = (0, 0)) -> np.ndarray:
    """
    Compute a named texture feature on a single 2D band array.

    value_range : fixed (lo, hi) normalization bounds — REQUIRED to be the
        same value across every call in a pipeline (training samples and
        every classification tile) for local_entropy/glcm_* to be
        meaningful and consistent. See raster_io.compute_percentile_range.
    origin : (row0, col0) of this array in absolute raster coordinates —
        only affects glcm_* (see glcm_feature_map's docstring); harmless to
        pass for other features.
    """
    name = name.lower()
    if name not in TEXTURE_REGISTRY:
        raise ValueError(f"Unknown texture feature '{name}'. Available: {list(TEXTURE_REGISTRY)}")
    return TEXTURE_REGISTRY[name](band, value_range=value_range, origin=origin).astype(np.float32)
