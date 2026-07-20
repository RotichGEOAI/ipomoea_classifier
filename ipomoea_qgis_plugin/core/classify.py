"""
classify.py
-----------
Random Forest training on point-sampled features, and full-raster
classification. RF is used rather than a deep model because with a
realistic training set size for one county (tens to low hundreds of
GPS-collected points), RF is far less prone to overfitting than a
CNN/YOLO approach and needs no GPU. This is intentionally Phase 1 —
see the plugin roadmap for when to graduate to texture/deep-learning
features (Phase 3) if RF accuracy plateaus.
"""

import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import joblib

from .indices import compute_index
from .raster_io import RasterStack


def train_classifier(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list,
    n_estimators: int = 300,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """
    Train a RandomForestClassifier and report held-out accuracy.

    Returns
    -------
    model : fitted RandomForestClassifier
    report : dict with test-set classification_report, confusion_matrix,
             cross-val scores, and feature_names (for reproducibility)
    """
    if len(np.unique(y)) < 2:
        raise ValueError(
            f"Need at least 2 distinct classes in labels, found: {np.unique(y)}. "
            "Your training points file needs both Ipomoea and non-Ipomoea samples."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    cv_scores = cross_val_score(model, X, y, cv=min(5, np.min(np.unique(y, return_counts=True)[1])))

    importances = dict(zip(feature_names, model.feature_importances_.round(4).tolist()))

    report = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "classes": sorted(np.unique(y).tolist()),
        "test_classification_report": classification_report(y_test, y_pred, output_dict=True),
        "test_confusion_matrix": confusion_matrix(y_test, y_pred, labels=sorted(np.unique(y))).tolist(),
        "cross_val_accuracy_mean": float(cv_scores.mean()),
        "cross_val_accuracy_std": float(cv_scores.std()),
        "feature_importances": importances,
        "feature_names": feature_names,
    }
    return model, report


def save_model(model, feature_names: list, path: str, texture_config: dict = None):
    """
    texture_config : optional dict {texture_names, texture_band, texture_value_range}
        recording exactly how texture features were computed at training time,
        so re-loading this model later (e.g. to classify a different scene)
        uses the SAME normalization range rather than silently recomputing a
        new one from whatever raster happens to be passed at that point —
        see texture.py's module docstring for why that would degrade accuracy.
    """
    payload = {"model": model, "feature_names": feature_names}
    if texture_config:
        payload["texture_config"] = texture_config
    joblib.dump(payload, path)


def load_model(path: str):
    payload = joblib.load(path)
    return payload["model"], payload["feature_names"], payload.get("texture_config")


def classify_raster(
    stack: RasterStack,
    model,
    feature_names: list,
    index_names: list,
    tile_size: int = 512,
    texture_names: list = None,
    texture_band: str = "nir",
    texture_value_range: tuple = None,
):
    """
    Run the trained model over the full raster in tiles (so this scales to
    scenes larger than fits comfortably in memory), returning:
      - class_map : (H, W) array of integer-encoded class predictions
      - prob_map  : (H, W) array of the winning class's predicted probability
                    (a simple confidence surface, per the roadmap's
                    "confidence scoring" output)
      - class_labels : list mapping integer code -> original class label,
                        indexed to match class_map's integer values

    When texture_names is given, each tile is read with an extra margin
    (texture.TEXTURE_MARGIN px) on every side so texture windows near the
    tile's edge are computed against real neighboring pixels rather than
    zero-padding — the margin is cropped back off before the tile's
    predictions are written into the output. Without this, tile boundaries
    would show visible seams in any texture-derived feature.

    texture_value_range : fixed (lo, hi) normalization bounds — MUST be the
        same value used when the model was trained (see
        raster_io.compute_percentile_range and sampling.extract_training_table's
        matching parameter). Passing None here (or a different range than
        training used) will silently degrade accuracy rather than error,
        since the model will see texture features on a different scale
        than it was trained on.
    """
    from rasterio.windows import Window
    from .texture import compute_texture, TEXTURE_MARGIN

    texture_names = texture_names or []
    margin = TEXTURE_MARGIN if texture_names else 0

    class_labels = list(model.classes_)
    label_to_int = {label: i for i, label in enumerate(class_labels)}

    class_map = np.full((stack.height, stack.width), -1, dtype=np.int16)
    prob_map = np.zeros((stack.height, stack.width), dtype=np.float32)

    for row_off in range(0, stack.height, tile_size):
        for col_off in range(0, stack.width, tile_size):
            h = min(tile_size, stack.height - row_off)
            w = min(tile_size, stack.width - col_off)

            if margin:
                # Padded (boundless) read: extends `margin` px past this tile's
                # edge in every direction, including past the raster's own
                # bounds where boundless fill kicks in.
                window = Window(col_off - margin, row_off - margin, w + 2 * margin, h + 2 * margin)
                bands = stack.read_bands(window=window, boundless=True, fill_value=0.0)
                tile_origin = (row_off - margin, col_off - margin)
            else:
                window = Window(col_off, row_off, w, h)
                bands = stack.read_bands(window=window)
                tile_origin = (row_off, col_off)

            feature_stack = {}
            for band_name, arr in bands.items():
                feature_stack[f"band_{band_name}"] = arr
            for idx_name in index_names:
                feature_stack[idx_name] = compute_index(idx_name, bands)
            for tex_name in texture_names:
                feature_stack[tex_name] = compute_texture(
                    tex_name, bands[texture_band],
                    value_range=texture_value_range, origin=tile_origin,
                )

            def crop(arr):
                return arr[margin:margin + h, margin:margin + w] if margin else arr

            # Assemble in the exact column order the model was trained on,
            # cropping the texture margin back off first so every feature
            # array is exactly (h, w) before flattening.
            flat_features = np.stack(
                [crop(feature_stack[name]).reshape(-1) for name in feature_names], axis=1
            )

            valid = np.all(np.isfinite(flat_features), axis=1)
            preds = np.full(flat_features.shape[0], -1, dtype=np.int16)
            probs = np.zeros(flat_features.shape[0], dtype=np.float32)

            if valid.any():
                pred_labels = model.predict(flat_features[valid])
                pred_probs = model.predict_proba(flat_features[valid])
                preds[valid] = [label_to_int[label] for label in pred_labels]
                probs[valid] = pred_probs.max(axis=1)

            class_map[row_off:row_off + h, col_off:col_off + w] = preds.reshape(h, w)
            prob_map[row_off:row_off + h, col_off:col_off + w] = probs.reshape(h, w)

    return class_map, prob_map, class_labels
