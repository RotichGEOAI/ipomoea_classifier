"""
dock_widget.py
--------------
The panel the user interacts with. Built directly in Python rather than
compiled from a .ui file with pyuic/pyrcc — one less build step, and it
means the plugin still works if the person just unzips it into their
QGIS plugins folder with no compilation.

Targets QGIS 4.0.3+ (Qt6): QgsMapLayerProxyModel.Filter.*, QgsTask.Flag.*,
and Qgis.MessageLevel.* are used in their scoped forms rather than the old
flat Qt5-era aliases — see plugin_main.py's docstring for why.

Layout:
  - Raster layer picker (from currently loaded QGIS layers)
  - Training points layer picker (from currently loaded QGIS layers)
  - Label field picker (populated from the chosen points layer's attributes)
  - Target class text entry
  - Band order entry (defaults to Blue=1,Green=2,Red=3,RedEdge=4,NIR=5)
  - Index checkboxes (NDVI, NDRE, SAVI, EVI, GNDVI)
  - Texture checkboxes (Phase 3: local_std, local_entropy, glcm_contrast,
    glcm_homogeneity) + texture band entry
  - Output folder picker
  - Run button + progress bar
  - Results text box (accuracy, confusion matrix, area summary, feature importances)
  - "Add result layers to map" checkbox

The actual classification work runs in a QgsTask background thread so QGIS's
UI doesn't freeze during training/classification on a large scene.
"""

import os
import json
import traceback

from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QDockWidget, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QLineEdit, QPushButton, QProgressBar, QTextEdit,
    QCheckBox, QGroupBox, QFileDialog, QLabel, QMessageBox
)
from qgis.core import (
    QgsProject, QgsMapLayerProxyModel, QgsVectorLayer, QgsRasterLayer,
    QgsTask, QgsApplication, Qgis
)
from qgis.gui import QgsMapLayerComboBox, QgsFieldComboBox

from .core.raster_io import open_stack, parse_band_order, DEFAULT_BAND_ORDER, compute_percentile_range
from .core.sampling import extract_training_table
from .core.classify import train_classifier, save_model, classify_raster
from .core.vectorize import vectorize_class_map, summarize_area
from .core.texture import NORMALIZED_TEXTURE_FEATURES

import rasterio


INDEX_OPTIONS = ["ndvi", "ndre", "savi", "evi", "gndvi"]
DEFAULT_INDICES = ["ndvi", "ndre", "savi"]
TEXTURE_OPTIONS = ["local_std", "local_entropy", "glcm_contrast", "glcm_homogeneity"]


class ClassificationTask(QgsTask):
    """
    Runs the full train -> classify -> vectorize pipeline off the main
    thread. Emits progress via setProgress() and stores results/errors
    on the task object for the dock widget to read back in the
    on-finished callback (QgsTask's documented pattern — you cannot
    safely touch widgets from within run(), which executes on a worker
    thread).
    """

    def __init__(self, params):
        super().__init__("Ipomoea classification", QgsTask.Flag.CanCancel)
        self.params = params
        self.error = None
        self.result = None

    def run(self):
        try:
            p = self.params
            self.setProgress(5)

            stack = open_stack(p["raster_path"], band_order=p["band_order"])
            self.setProgress(10)

            # Texture normalization range must be computed once (from the
            # whole raster) and reused identically for both training-time
            # sampling and every tile of full-scene classification below —
            # see texture.py's module docstring for why per-call percentiles
            # would silently break train/inference consistency.
            texture_value_range = None
            if any(t in NORMALIZED_TEXTURE_FEATURES for t in p["texture_names"]):
                texture_value_range = compute_percentile_range(stack, p["texture_band"])
            self.setProgress(20)

            X, y, feature_names = extract_training_table(
                stack, p["points_path"], p["label_field"], p["indices"],
                layer=p.get("points_layer_name"),
                texture_names=p["texture_names"],
                texture_band=p["texture_band"],
                texture_value_range=texture_value_range,
            )
            self.setProgress(35)

            model, report = train_classifier(X, y, feature_names, n_estimators=p["n_estimators"])
            self.setProgress(50)

            if self.isCanceled():
                return False

            model_path = os.path.join(p["output_dir"], "model.joblib")
            texture_config = None
            if p["texture_names"]:
                texture_config = {
                    "texture_names": p["texture_names"],
                    "texture_band": p["texture_band"],
                    "texture_value_range": texture_value_range,
                }
            save_model(model, feature_names, model_path, texture_config=texture_config)

            report_path = os.path.join(p["output_dir"], "training_report.json")
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2)

            self.setProgress(60)
            class_map, prob_map, class_labels = classify_raster(
                stack, model, feature_names, p["indices"], tile_size=p["tile_size"],
                texture_names=p["texture_names"], texture_band=p["texture_band"],
                texture_value_range=texture_value_range,
            )
            self.setProgress(85)

            if self.isCanceled():
                return False

            gdf = vectorize_class_map(
                class_map, prob_map, class_labels, stack.transform, stack.crs,
                target_class=p["target_class"]
            )
            vector_path = os.path.join(p["output_dir"], f"{p['target_class']}_detections.gpkg")
            summary = {}
            if not gdf.empty:
                gdf.to_file(vector_path, driver="GPKG")
                summary = summarize_area(gdf)
            else:
                vector_path = None

            class_raster_path = os.path.join(p["output_dir"], "classified_raster.tif")
            out_profile = stack.profile.copy()
            out_profile.update(count=1, dtype="int16", nodata=-1)
            with rasterio.open(class_raster_path, "w", **out_profile) as dst:
                dst.write(class_map, 1)

            self.setProgress(100)
            self.result = {
                "report": report,
                "summary": summary,
                "vector_path": vector_path,
                "class_raster_path": class_raster_path,
                "n_polygons": 0 if gdf.empty else len(gdf),
            }
            return True

        except Exception as e:
            self.error = f"{e}\n\n{traceback.format_exc()}"
            return False


class IpomoeaDockWidget(QDockWidget):

    def __init__(self, iface, parent=None):
        super().__init__("Ipomoea EO Classifier", parent)
        self.iface = iface
        self.current_task = None
        self._build_ui()

    def _build_ui(self):
        container = QWidget()
        layout = QVBoxLayout()

        # --- Inputs group ---
        inputs_group = QGroupBox("Inputs")
        form = QFormLayout()

        self.raster_combo = QgsMapLayerComboBox()
        self.raster_combo.setFilters(QgsMapLayerProxyModel.Filter.RasterLayer)
        form.addRow("Raster (multiband imagery):", self.raster_combo)

        self.points_combo = QgsMapLayerComboBox()
        self.points_combo.setFilters(QgsMapLayerProxyModel.Filter.PointLayer)
        self.points_combo.layerChanged.connect(self._on_points_layer_changed)
        form.addRow("Training points layer:", self.points_combo)

        self.label_field_combo = QgsFieldComboBox()
        form.addRow("Label field:", self.label_field_combo)

        self.target_class_edit = QLineEdit()
        self.target_class_edit.setPlaceholderText("e.g. ipomoea")
        form.addRow("Target class value:", self.target_class_edit)

        self.band_order_edit = QLineEdit()
        self.band_order_edit.setText("blue=1,green=2,red=3,red_edge=4,nir=5")
        self.band_order_edit.setToolTip(
            "Maps semantic band names to 1-based band positions in the raster. "
            "Adjust if your stack isn't ordered Blue/Green/Red/RedEdge/NIR."
        )
        form.addRow("Band order:", self.band_order_edit)

        inputs_group.setLayout(form)
        layout.addWidget(inputs_group)

        # --- Indices group ---
        indices_group = QGroupBox("Spectral indices to use as features")
        indices_layout = QHBoxLayout()
        self.index_checkboxes = {}
        for name in INDEX_OPTIONS:
            cb = QCheckBox(name.upper())
            cb.setChecked(name in DEFAULT_INDICES)
            self.index_checkboxes[name] = cb
            indices_layout.addWidget(cb)
        indices_group.setLayout(indices_layout)
        layout.addWidget(indices_group)

        # --- Texture group (Phase 3) ---
        texture_group = QGroupBox("Texture / canopy-structure features (Phase 3, optional)")
        texture_outer = QVBoxLayout()
        texture_checkboxes_row = QHBoxLayout()
        self.texture_checkboxes = {}
        for name in TEXTURE_OPTIONS:
            cb = QCheckBox(name.replace("_", " "))
            cb.setChecked(False)
            self.texture_checkboxes[name] = cb
            texture_checkboxes_row.addWidget(cb)
        texture_outer.addLayout(texture_checkboxes_row)

        texture_band_row = QFormLayout()
        self.texture_band_edit = QLineEdit("nir")
        self.texture_band_edit.setToolTip(
            "Which band to compute texture on. Default 'nir' — canopy structure "
            "differences typically show up most clearly there."
        )
        texture_band_row.addRow("Texture band:", self.texture_band_edit)
        texture_outer.addLayout(texture_band_row)

        texture_hint = QLabel(
            "Use these when your target species looks spectrally similar to "
            "co-occurring vegetation (similar NDVI/NDRE) but has different "
            "canopy structure. Leave unchecked to run spectral-only, like Phase 1."
        )
        texture_hint.setWordWrap(True)
        texture_outer.addWidget(texture_hint)

        texture_group.setLayout(texture_outer)
        layout.addWidget(texture_group)

        # --- Output group ---
        output_group = QGroupBox("Output")
        output_form = QFormLayout()
        output_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_output_dir)
        output_row.addWidget(self.output_dir_edit)
        output_row.addWidget(browse_btn)
        output_form.addRow("Output folder:", output_row)

        self.add_to_map_checkbox = QCheckBox("Add result layers to map when done")
        self.add_to_map_checkbox.setChecked(True)
        output_form.addRow(self.add_to_map_checkbox)

        output_group.setLayout(output_form)
        layout.addWidget(output_group)

        # --- Run controls ---
        run_row = QHBoxLayout()
        self.run_button = QPushButton("Train + Classify")
        self.run_button.clicked.connect(self._on_run_clicked)
        run_row.addWidget(self.run_button)
        layout.addLayout(run_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready.")
        layout.addWidget(self.status_label)

        # --- Results ---
        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout()
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        results_layout.addWidget(self.results_text)
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)

        layout.addStretch()
        container.setLayout(layout)
        self.setWidget(container)

    def _on_points_layer_changed(self, layer):
        self.label_field_combo.setLayer(layer)

    def _browse_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder")
        if d:
            self.output_dir_edit.setText(d)

    def _validate_inputs(self):
        raster_layer = self.raster_combo.currentLayer()
        points_layer = self.points_combo.currentLayer()

        if raster_layer is None:
            return None, "Select a raster layer."
        if points_layer is None:
            return None, "Select a training points layer."
        if not self.label_field_combo.currentField():
            return None, "Select a label field."
        if not self.target_class_edit.text().strip():
            return None, "Enter the target class value (must match a value in the label field)."
        if not self.output_dir_edit.text().strip():
            return None, "Select an output folder."
        selected_indices = [name for name, cb in self.index_checkboxes.items() if cb.isChecked()]
        if not selected_indices:
            return None, "Select at least one spectral index."

        selected_texture = [name for name, cb in self.texture_checkboxes.items() if cb.isChecked()]
        texture_band = self.texture_band_edit.text().strip() or "nir"

        try:
            band_order = parse_band_order(self.band_order_edit.text())
        except Exception:
            return None, "Band order must look like: blue=1,green=2,red=3,red_edge=4,nir=5"

        if selected_texture and texture_band not in band_order:
            return None, (
                f"Texture band '{texture_band}' isn't one of the mapped band names "
                f"in Band order ({list(band_order)}). Fix the texture band or band order."
            )

        points_source = points_layer.source()
        points_path, points_layer_name = self._parse_ogr_source(points_source)

        os.makedirs(self.output_dir_edit.text().strip(), exist_ok=True)

        params = {
            "raster_path": raster_layer.source(),
            "points_path": points_path,
            "points_layer_name": points_layer_name,
            "label_field": self.label_field_combo.currentField(),
            "target_class": self.target_class_edit.text().strip(),
            "indices": selected_indices,
            "texture_names": selected_texture,
            "texture_band": texture_band,
            "band_order": band_order,
            "output_dir": self.output_dir_edit.text().strip(),
            "n_estimators": 300,
            "tile_size": 512,
        }
        return params, None

    @staticmethod
    def _parse_ogr_source(source_string):
        """
        QGIS encodes a picked layer's source as e.g.
        '/path/to/points.gpkg|layername=training_points' for multi-layer
        containers like GeoPackage, or just '/path/to/points.shp' for a
        Shapefile. Split those apart so the correct named layer gets
        sampled rather than geopandas defaulting to the first layer in
        the file.
        """
        if "|" not in source_string:
            return source_string, None
        path, *parts = source_string.split("|")
        layer_name = None
        for part in parts:
            if part.startswith("layername="):
                layer_name = part.split("=", 1)[1]
        return path, layer_name

    def _on_run_clicked(self):
        params, error = self._validate_inputs()
        if error:
            QMessageBox.warning(self, "Ipomoea EO Classifier", error)
            return

        self.run_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Running…")
        self.results_text.clear()

        self.current_task = ClassificationTask(params)
        self.current_task.progressChanged.connect(
            lambda: self.progress_bar.setValue(int(self.current_task.progress()))
        )
        self.current_task.taskCompleted.connect(self._on_task_finished)
        self.current_task.taskTerminated.connect(self._on_task_finished)
        QgsApplication.taskManager().addTask(self.current_task)

    def _on_task_finished(self):
        self.run_button.setEnabled(True)

        if self.current_task.error:
            self.status_label.setText("Failed.")
            self.results_text.setPlainText(f"Error:\n{self.current_task.error}")
            self.iface.messageBar().pushMessage(
                "Ipomoea EO Classifier", "Classification failed — see panel for details.",
                level=Qgis.MessageLevel.Critical, duration=8
            )
            return

        result = self.current_task.result
        if result is None:
            self.status_label.setText("Cancelled.")
            return

        self.status_label.setText("Done.")
        report = result["report"]
        summary_lines = [
            f"Cross-val accuracy: {report['cross_val_accuracy_mean']:.3f} "
            f"(+/- {report['cross_val_accuracy_std']:.3f})",
            f"Classes: {', '.join(report['classes'])}",
            f"Train/test samples: {report['n_train']}/{report['n_test']}",
            "",
            f"Detections for target class: {result['n_polygons']} polygon(s)",
            "",
            "Area summary (hectares):",
            json.dumps(result["summary"], indent=2) if result["summary"] else "(no polygons of target class found)",
            "",
            "Feature importances:",
            json.dumps(report["feature_importances"], indent=2),
        ]
        self.results_text.setPlainText("\n".join(summary_lines))

        if self.add_to_map_checkbox.isChecked():
            self._load_result_layers(result)

        self.iface.messageBar().pushMessage(
            "Ipomoea EO Classifier", "Classification complete.", level=Qgis.MessageLevel.Success, duration=5
        )

    def _load_result_layers(self, result):
        project = QgsProject.instance()

        if result["vector_path"]:
            vlayer = QgsVectorLayer(result["vector_path"], "Ipomoea detections", "ogr")
            if vlayer.isValid():
                project.addMapLayer(vlayer)

        rlayer = QgsRasterLayer(result["class_raster_path"], "Classified raster (all classes)")
        if rlayer.isValid():
            project.addMapLayer(rlayer)
