"""
Required entry point: QGIS loads the plugin by calling classFactory(iface)
from this file. Keep this file minimal and defer heavy imports (sklearn,
rasterio, etc.) to plugin_main.py / core/, so the plugin doesn't slow down
QGIS startup or fail to *load* just because an optional dependency check
needs to happen — that check is handled gracefully inside the plugin itself.
"""


def classFactory(iface):
    from .plugin_main import IpomoeaClassifierPlugin
    return IpomoeaClassifierPlugin(iface)
