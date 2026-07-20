"""
plugin_main.py
--------------
Standard QGIS plugin lifecycle class: adds a toolbar icon + menu entry,
shows/hides the dock widget, and cleans up on unload.

Targets QGIS 4.0.3+ (Qt6). Two API changes from the Qt5-era QGIS 3.x style
matter here, per QGIS's own Qt5->Qt6 plugin migration guide
(https://github.com/qgis/QGIS/wiki/Plugin-migration-to-be-compatible-with-Qt5-and-Qt6):
  - QAction moved from QtWidgets to QtGui in Qt6.
  - Enums are scoped (Qt.DockWidgetArea.RightDockWidgetArea, not the old
    flat Qt.RightDockWidgetArea) — QGIS 4 keeps some deprecated flat
    aliases working where feasible, but that's not guaranteed for the
    whole 4.x series, so this uses the scoped forms throughout.

Dependency handling: rasterio and GDAL usually ship with QGIS itself, but
scikit-learn, geopandas, and joblib often do NOT. Rather than fail silently
or crash on import, this checks at load time and shows a clear, actionable
message box telling the user exactly what to install and how, since QGIS's
bundled Python environment needs pip run against ITS interpreter specifically
(not the system Python) — a common point of confusion.
"""

import os

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QMessageBox
from qgis.PyQt.QtGui import QAction, QIcon


# Maps the name Python imports (left) to the name pip installs (right).
# scikit-learn is the one case here where these differ: `import sklearn`
# is correct, but `pip install sklearn` installs a deliberate decoy
# package on PyPI that does nothing but error and tell you to install
# scikit-learn instead — so any install instructions shown to the user
# must use the pip name, not the import name.
REQUIRED_PACKAGES = {
    "rasterio": "rasterio",
    "geopandas": "geopandas",
    "shapely": "shapely",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "scipy": "scipy",
    "joblib": "joblib",
}


def check_dependencies():
    """Returns a list of missing packages' PIP install names (empty if all present)."""
    missing = []
    for import_name, pip_name in REQUIRED_PACKAGES.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pip_name)
    return missing


class IpomoeaClassifierPlugin:

    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.dock_widget = None
        self.action = None

    def initGui(self):
        icon_path = os.path.join(self.plugin_dir, "icon.png")
        self.action = QAction(QIcon(icon_path), "Ipomoea EO Classifier", self.iface.mainWindow())
        self.action.triggered.connect(self.run)
        self.action.setCheckable(True)

        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu("&Ipomoea EO Classifier", self.action)

    def unload(self):
        self.iface.removePluginMenu("&Ipomoea EO Classifier", self.action)
        self.iface.removeToolBarIcon(self.action)
        if self.dock_widget is not None:
            self.iface.removeDockWidget(self.dock_widget)
            self.dock_widget = None

    def run(self):
        missing = check_dependencies()
        if missing:
            QMessageBox.warning(
                self.iface.mainWindow(),
                "Ipomoea EO Classifier — missing dependencies",
                "The following Python packages are required but not installed in "
                "QGIS's Python environment:\n\n"
                f"  {', '.join(missing)}\n\n"
                "Install them against QGIS's own Python interpreter, not your system "
                "Python. On Windows, use the OSGeo4W Shell:\n"
                "  py3_env\n"
                f"  python -m pip install {' '.join(missing)}\n\n"
                "On Linux/macOS, find QGIS's Python path via the QGIS Python Console:\n"
                "  import sys; print(sys.executable)\n"
                f"then run that interpreter's pip install {' '.join(missing)}.\n\n"
                "Restart QGIS after installing.",
            )
            self.action.setChecked(False)
            return

        if self.dock_widget is None:
            # Deferred import: only touch PyQt widget code (and therefore only
            # require the dependency check to have already passed) once the
            # user actually opens the panel.
            from .dock_widget import IpomoeaDockWidget
            self.dock_widget = IpomoeaDockWidget(self.iface)
            self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_widget)
            self.dock_widget.visibilityChanged.connect(
                lambda visible: self.action.setChecked(visible)
            )

        self.dock_widget.setVisible(not self.dock_widget.isVisible())
        self.action.setChecked(self.dock_widget.isVisible())
