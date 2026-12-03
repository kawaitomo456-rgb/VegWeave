# Build a relocatable Windows folder; no local Python installation required.
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, copy_metadata, collect_data_files
import ssl

root = Path(SPECPATH)
datas = [(str(root/name), ".") for name in ("feature_engine.py", "gsi_dem.py")]
datas += [(str(root/"assets"/"VegWeave.ico"), "assets")]
datas += collect_data_files("PySide6", includes=["translations/qtbase_ja.qm"])
# Preserve additional CA policy data when building from a customized Python runtime.
ssl_policy = Path(ssl.__file__).with_name("codex-rejected-cas.pem")
if ssl_policy.is_file():
    datas.append((str(ssl_policy), "."))
binaries, hiddenimports = [], ["matplotlib.backends.backend_svg"]
for package in ("rasterio", "fiona", "lightgbm", "certifi", "shapely", "pyproj", "osmnx", "geopandas", "pyogrio"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden
datas += collect_data_files("skimage", includes=["**/*.pyi"])
# scikit-image resolves public functions lazily from its typing stubs.
hiddenimports += ["skimage.segmentation._watershed", "skimage.segmentation._watershed_cy"]
for package in ("scikit-learn", "joblib", "lightgbm", "numpy", "scipy"):
    datas += copy_metadata(package)
a = Analysis([str(root/"vegetation_app.py")], pathex=[str(root)],
    binaries=binaries, datas=datas, hiddenimports=hiddenimports,
    hookspath=[], hooksconfig={"matplotlib": {"backends": ["Agg"]}},
    runtime_hooks=[], excludes=["tkinter", "IPython", "pytest"], noarchive=False)
pyz = PYZ(a.pure)
# Qt 6.12 uses Windows' system ICU API. A same-named Conda/Poppler ICU from
# the build host exports version-suffixed symbols and must not shadow it.
a.binaries = [entry for entry in a.binaries if not (
    "\\" not in entry[0] and "/" not in entry[0] and entry[0].lower().startswith(("icuuc", "icuin", "icudt")))]
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VegWeave",
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
    console=False, disable_windowed_traceback=False,version=str(root/'version_info.txt'),
    icon=str(root/'assets'/'VegWeave.ico'))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="VegWeave")
