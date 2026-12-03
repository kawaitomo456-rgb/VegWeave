"""Rebuild the Windows executable in a local, explicitly specified directory."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import importlib.metadata
import json


def distribution_files(root, target):
    for item in root.glob("*.txt"):
        if not item.name.startswith("requirements") and item.name!="version_info.txt":
            shutil.copy2(item, target/item.name)
    for name in ('README.md', 'LICENSE'):
        if (root/name).is_file():
            shutil.copy2(root/name,target/name)
    illustration = root/'assets'/'vegetation_example.png'
    if illustration.is_file():
        (target/'assets').mkdir(exist_ok=True)
        shutil.copy2(illustration,target/'assets'/illustration.name)
    if (root/"licenses").is_dir():
        shutil.copytree(root/"licenses", target/"licenses", dirs_exist_ok=True)
    versions = {"Python": sys.version}
    packages = ["numpy", "rasterio", "fiona", "scikit-learn", "Pillow", "certifi", "scipy", "lightgbm",
                "joblib", "matplotlib", "PySide6-Essentials", "shiboken6", "pyinstaller",
                "shapely", "scikit-image", "imageio", "lazy-loader", "networkx", "tifffile",
                "osmnx", "geopandas", "pandas", "pyproj", "pyogrio", "requests", "urllib3", "charset-normalizer", "idna"]
    for package in packages:
        dist = importlib.metadata.distribution(package)
        versions[package] = dist.version
        for entry in dist.files or []:
            if not any(token in entry.name.lower() for token in ("license", "copying", "notice")):
                continue
            source = Path(dist.locate_file(entry))
            if not source.is_file():
                continue
            destination = target/"licenses"/package/Path(*[p for p in entry.parts if p not in ("..", ".")])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    license_path = Path(sys.base_prefix)/"LICENSE.txt"
    if license_path.exists():
        (target/"licenses"/"Python").mkdir(parents=True, exist_ok=True)
        shutil.copy2(license_path, target/"licenses"/"Python"/"LICENSE.txt")
    (target/"runtime_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    (root/"requirements-locked.txt").write_text("\n".join(f"{name}=={versions[name]}" for name in packages)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = dict(os.environ, MPLBACKEND="Agg")
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(args.dist.resolve()),
               "--workpath", str(args.work.resolve()), str(root/"VegWeave.spec")]
    subprocess.run(command, check=True, env=env)
    target = args.dist/"VegWeave"
    distribution_files(root, target)
    print(f"Built: {target/'VegWeave.exe'}")


if __name__ == "__main__":
    main()
