"""
cli.py
------
End-to-end Phase 1 pipeline:

  1. Read a multiband raster (Sentinel-2 clip or similar)
  2. Sample spectral indices + raw bands at your labeled training points
  3. Train a Random Forest classifier, report accuracy
  4. Classify the full raster tile-by-tile
  5. Vectorize the target class to a GeoPackage with area statistics

Example usage
-------------
    python cli.py \\
        --raster kajiado_sentinel2_clip.tif \\
        --points training_points.gpkg \\
        --label-field species \\
        --target-class ipomoea \\
        --indices ndvi ndre savi \\
        --output-dir ./output

Training points file requirements:
    A point vector file (GeoPackage/Shapefile/GeoJSON) with a column
    (e.g. "species") whose values include your target class label
    (e.g. "ipomoea") and at least one contrasting label
    (e.g. "other_vegetation", "bare_soil").

Band order:
    Defaults to a 5-band Blue/Green/Red/RedEdge/NIR stack (positions 1-5).
    Override with --band-order if your raster's bands are ordered differently,
    e.g.: --band-order "blue=1,green=2,red=3,red_edge=5,nir=8"
"""

import argparse
import json
import os
import sys

import rasterio

from raster_io import open_stack, parse_band_order, DEFAULT_BAND_ORDER, compute_percentile_range
from sampling import extract_training_table
from classify import train_classifier, save_model, classify_raster
from vectorize import vectorize_class_map, summarize_area
from texture import NORMALIZED_TEXTURE_FEATURES


def main():
    parser = argparse.ArgumentParser(description="Ipomoea (or general invasive species) EO classifier — Phase 1")
    parser.add_argument("--raster", required=True, help="Path to multiband raster (e.g. Sentinel-2 clip, GeoTIFF)")
    parser.add_argument("--points", required=True, help="Path to labeled training points (GeoPackage/Shapefile/GeoJSON)")
    parser.add_argument("--label-field", required=True, help="Column name in points file holding the class label")
    parser.add_argument("--target-class", required=True, help="Class label to vectorize as the species of interest, e.g. 'ipomoea'")
    parser.add_argument("--indices", nargs="+", default=["ndvi", "ndre", "savi"],
                         help="Spectral indices to compute as features (default: ndvi ndre savi)")
    parser.add_argument("--texture", nargs="*", default=[],
                         choices=["local_std", "local_entropy", "glcm_contrast", "glcm_homogeneity"],
                         help="Optional texture/canopy-structure features to add (Phase 3). "
                              "Useful when the target species has similar spectral signature "
                              "to co-occurring vegetation but different canopy structure.")
    parser.add_argument("--texture-band", default="nir",
                         help="Which band to compute texture features on (default: nir)")
    parser.add_argument("--band-order", default=None,
                         help="Override band mapping, e.g. 'blue=1,green=2,red=3,red_edge=4,nir=5'")
    parser.add_argument("--n-estimators", type=int, default=300, help="Random Forest tree count")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile size (px) for windowed raster classification")
    parser.add_argument("--output-dir", default="./output", help="Directory to write model, report, and vector output")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    band_order = parse_band_order(args.band_order) if args.band_order else DEFAULT_BAND_ORDER
    print(f"[1/5] Opening raster: {args.raster}")
    stack = open_stack(args.raster, band_order=band_order)
    print(f"      -> {stack.width}x{stack.height} px, CRS={stack.crs}, bands mapped: {band_order}")

    print(f"[2/5] Sampling training points from: {args.points}")
    texture_value_range = None
    if any(t in NORMALIZED_TEXTURE_FEATURES for t in args.texture):
        texture_value_range = compute_percentile_range(stack, args.texture_band)
        print(f"      -> fixed texture normalization range on '{args.texture_band}': "
              f"{texture_value_range[0]:.4f} to {texture_value_range[1]:.4f} "
              f"(computed once, reused for training and classification)")

    X, y, feature_names = extract_training_table(
        stack, args.points, args.label_field, args.indices,
        texture_names=args.texture, texture_band=args.texture_band,
        texture_value_range=texture_value_range,
    )
    print(f"      -> {len(X)} labeled samples, {len(feature_names)} features, classes={sorted(set(y))}")
    if args.texture:
        print(f"      -> texture features included: {args.texture} (on band '{args.texture_band}')")

    print(f"[3/5] Training Random Forest ({args.n_estimators} trees)")
    model, report = train_classifier(X, y, feature_names, n_estimators=args.n_estimators)
    print(f"      -> cross-val accuracy: {report['cross_val_accuracy_mean']:.3f} "
          f"(+/- {report['cross_val_accuracy_std']:.3f})")
    model_path = os.path.join(args.output_dir, "model.joblib")
    texture_config = None
    if args.texture:
        texture_config = {
            "texture_names": args.texture,
            "texture_band": args.texture_band,
            "texture_value_range": texture_value_range,
        }
    save_model(model, feature_names, model_path, texture_config=texture_config)
    report_path = os.path.join(args.output_dir, "training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"      -> model saved to {model_path}")
    print(f"      -> training report saved to {report_path}")

    if args.target_class not in report["classes"]:
        print(f"WARNING: --target-class '{args.target_class}' not among trained classes "
              f"{report['classes']}. Vectorization output will be empty.", file=sys.stderr)

    print(f"[4/5] Classifying full raster in {args.tile_size}px tiles")
    class_map, prob_map, class_labels = classify_raster(
        stack, model, feature_names, args.indices, tile_size=args.tile_size,
        texture_names=args.texture, texture_band=args.texture_band,
        texture_value_range=texture_value_range,
    )
    print(f"      -> classified {stack.width}x{stack.height} px, classes: {class_labels}")

    print(f"[5/5] Vectorizing class '{args.target_class}'")
    gdf = vectorize_class_map(
        class_map, prob_map, class_labels, stack.transform, stack.crs, target_class=args.target_class
    )
    vector_path = os.path.join(args.output_dir, f"{args.target_class}_detections.gpkg")
    if not gdf.empty:
        gdf.to_file(vector_path, driver="GPKG")
        summary = summarize_area(gdf)
        print(f"      -> {len(gdf)} polygons written to {vector_path}")
        print(f"      -> area summary: {json.dumps(summary, indent=2)}")
        summary_path = os.path.join(args.output_dir, "area_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
    else:
        print(f"      -> no polygons found for class '{args.target_class}' (nothing written)")

    # Also write the full classified raster (all classes) as a GeoTIFF, useful to
    # load in QGIS to sanity-check the classifier visually alongside the vector output.
    class_raster_path = os.path.join(args.output_dir, "classified_raster.tif")
    out_profile = stack.profile.copy()
    out_profile.update(count=1, dtype="int16", nodata=-1)
    with rasterio.open(class_raster_path, "w", **out_profile) as dst:
        dst.write(class_map, 1)
    print(f"      -> full classified raster written to {class_raster_path}")

    print("\nDone. Outputs in:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
