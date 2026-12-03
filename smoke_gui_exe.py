"""Exercise the packaged worker using artificial rasters; does not use user data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import rasterio
from rasterio.transform import from_origin

from gui_jobs import build_arguments, defaults


def exercise(executable, root):
    root = root.resolve()
    root.mkdir(parents=True)
    (root/"temp").mkdir()
    rng = np.random.default_rng(8)
    labels = np.where(np.indices((64, 64))[1] < 32, 1, 2).astype(np.uint8)
    labels[:2] = labels[-2:] = 0
    labels[:, :2] = labels[:, -2:] = 0
    rgb = np.empty((3, 64, 64), np.uint8)
    for band, base in enumerate((np.where(labels == 1, 200, 40), np.where(labels == 1, 40, 200), np.full(labels.shape, 60))):
        rgb[band] = np.clip(base+rng.integers(-15, 16, labels.shape), 1, 255)
    rgb[:, labels == 0] = 0
    image, new_image, teacher = root/"人工画像.tif", root/"新画像.tif", root/"教師.tif"
    for path, data, trans in ((image, rgb, from_origin(380000, 3950000, 1, 1)),
                             (new_image, rgb, from_origin(380100, 3950100, 1, 1)),
                             (teacher, labels[None], from_origin(380000, 3950000, 1, 1))):
        with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=len(data), dtype="uint8",
                           crs="EPSG:32654", transform=trans, nodata=0) as dst:
            dst.write(data)
    names = root/"クラス名.csv"
    names.write_text("cluster_id,class_name\n1,樹林\n2,草地\n", encoding="utf-8-sig")
    records = []
    def run(name, action, **values):
        fields = defaults(action)
        fields.update(out=str(root/name), **values)
        arguments = build_arguments(action, fields)
        manifest = root/f"{name}.job.json"
        log = root/f"{name}.log"
        manifest.write_text(json.dumps(dict(action=action, arguments=arguments, log=str(log)), ensure_ascii=False), encoding="utf-8")
        env = dict(os.environ, VEGWEAVE_HOME=str(root/"state"), MPLCONFIGDIR=str(root/"mpl"),
                   TEMP=str(root/"temp"), TMP=str(root/"temp"))
        started = time.monotonic()
        with log.open("ab") as stream:
            process = subprocess.run([str(executable.resolve()), "--worker", str(manifest)], stdout=stream,
                                     stderr=subprocess.STDOUT, env=env, timeout=180,
                                     creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        result_path = manifest.with_suffix(".result.json")
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        if process.returncode != 0 or not result.get("ok"):
            raise RuntimeError(f"{name} failed ({process.returncode}): {log.read_text(encoding='utf-8', errors='replace')[-6000:]}")
        records.append(dict(name=name, action=action, seconds=time.monotonic()-started, ok=True))
        print(f"PASS {name}", flush=True)
        return root/name
    clustered = run("kmeans", "cluster", image=str(image), features=["rgb"], clusters="2", samples="300",
                    k_search_enabled=True, k_min="1", k_max="3", k_repeats="1", silhouette_samples="150", k_plot_samples="100")
    assert not list((clustered/"k_search").glob("silhouette_k_*"))
    run("sieve", "sieve", classification=str(clustered/"clusters.tif"), area_m2="3")
    exported = run("named", "export", classification=str(teacher), labels=str(names), vector_format="gpkg")
    for algorithm in ("rf", "svm", "lightgbm"):
        model_dir = run(f"model_{algorithm}", "train", features=str(clustered/"features.tif"),
            feature_config=str(clustered/"run_info.json"), labels=str(exported/"classified.gpkg"),
            classes=str(exported/"class_mapping.csv"), algorithm=algorithm, trials="1", cv="2",
            spatial_block_m="8", buffer_m="0", samples_per_class="140", label_layer="classified", jobs="2")
        predicted = run(f"predict_{algorithm}", "predict", model=str(model_dir/"model.joblib"), image=str(new_image), sieve_area_m2="3")
        with rasterio.open(predicted/"prediction.tif") as src:
            assert (src.read(1)[labels != 0] == labels[labels != 0]).mean() > .95
            assert src.transform.c == 380100
    regenerated = run("regenerated", "features", image=str(image), feature_config=str(clustered/"run_info.json"), region="whole")
    with rasterio.open(regenerated/"features.tif") as left, rasterio.open(clustered/"features.tif") as right:
        np.testing.assert_array_equal(left.read(), right.read())
    # Offline DEM/terrain check also exercises bundled projection data and TLS certificates.
    from PIL import Image
    from rasterio.warp import transform
    cache = root/"dem_cache"
    mx, my = transform("EPSG:32654", "EPSG:3857", [379800, 380300], [3949700, 3950200])
    half = 20037508.342789244
    tx = np.floor((np.array(mx)+half)/(2*half)*(1<<15)).astype(int)
    ty = np.floor((half-np.array(my))/(2*half)*(1<<15)).astype(int)
    for x in range(min(tx)-1, max(tx)+2):
        for y in range(min(ty)-1, max(ty)+2):
            path = cache/"dem5a_png"/"15"/str(x)/f"{y}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (256, 256), (0, 7, 208)).save(path)  # 20 m, artificial.
    run("dem_features", "cluster", image=str(image), features=[code for code in ("rgb", "hsv", "vegetation", "texture", "edge", "elevation", "terrain", "curvature")],
        clusters="2", samples="300", dem_source="DEM5A", cache_dir=str(cache), terrain_resolution="5")
    (root/"smoke_report.json").write_text(json.dumps(dict(ok=True, artificial_data=True, tests=records), indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exercise(args.exe, args.out)
