"""Replay a saved feature recipe and classify a new orthomosaic with a trained model."""
import argparse
import colorsys
import csv
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
import rasterio

from feature_engine import local_metric_geometry
from runtime_utils import Progress
from supervised_core import feature_code_compatible
from supervised_io import generate_features, region


def predict_image(model, image, out, bbox=None, aoi=None, layer=None, cache_dir=None, cache_days=7,
                  tile_limit=None, terrain_max_cells=None, block_size=256,
                  allow_resolution_change=False, sieve_area_m2=0, dsm=None):
    out = Path(out)
    if out.exists():
        raise ValueError("Use a new output directory")
    bundle = joblib.load(model)
    tile_limit = tile_limit if tile_limit is not None else bundle["recipe"].get("tile_limit", 2000)
    terrain_max_cells = terrain_max_cells if terrain_max_cells is not None else bundle["recipe"].get("terrain_max_cells", 2000000)
    if not 16 <= block_size <= 1024 or tile_limit < 1 or terrain_max_cells < 1 or not math.isfinite(cache_days) or cache_days < 0 or sieve_area_m2 < 0:
        raise ValueError("Invalid processing size, limits, cache lifetime or sieve area")
    if bundle.get("format_version") != 1 or not feature_code_compatible(bundle.get("feature_code_hash"), bundle.get("recipe", {})):
        raise ValueError("Use the same tool package version that trained this model; feature implementation differs")
    if "dsm" in bundle["recipe"]["features"] and not dsm:
        raise ValueError("This model was trained with DSM. Supply --dsm for the new image.")
    if dsm and "dsm" not in bundle["recipe"]["features"]:
        raise ValueError("This model was not trained with DSM. Omit --dsm or train a model with DSM features.")
    import sklearn
    if bundle["versions"]["sklearn"] != sklearn.__version__:
        raise ValueError("Use the same scikit-learn version as training: " + bundle["versions"]["sklearn"])
    with rasterio.open(image) as src:
        if not src.crs:
            raise ValueError("New image has no CRS")
        crop, _ = region(src, bbox, aoi, layer)
        _, dx, dy, _ = local_metric_geometry(src, crop, bundle["recipe"].get("terrain_crs"))
        before = np.array(bundle["training_pixel_m"])
        if np.any(np.abs(np.array([dx, dy])/before-1) > .2):
            message = f"Image pixel spacing differs by >20%: training={before.tolist()}, new={[dx, dy]}."
            if not allow_resolution_change and set(bundle["recipe"]["features"]) & {"texture", "edge"}:
                raise ValueError(message + " Resample first or explicitly use --allow-resolution-change.")
            print("WARNING: " + message, flush=True)
    out.mkdir(parents=True)
    start = time.perf_counter()
    report = {"complete": False, "model": str(Path(model).resolve()), "image": str(Path(image).resolve()),
              "algorithm": bundle["algorithm"], "recipe": bundle["recipe"], "classes": bundle["classes"],
              "training_pixel_m": bundle["training_pixel_m"], "prediction_pixel_m": [dx, dy]}
    info_path = out/"prediction_info.json"
    info_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        features, metadata = generate_features(image, bundle["recipe"], out, bbox, aoi, layer,
                    cache_dir, cache_days, tile_limit, terrain_max_cells, block_size, dsm=dsm)
        classes = bundle["classes"]
        palette = {0: (0, 0, 0, 0)}
        for code, item in classes.items():
            try:
                text = item.get("color_hex", "").lstrip("#")
                if len(text) != 6:
                    raise ValueError()
                color = tuple(int(text[i:i+2], 16) for i in (0, 2, 4))
            except ValueError:
                color = tuple(round(255*v) for v in colorsys.hsv_to_rgb((code*.61803398875) % 1, .65, .9))
            palette[code] = (*color, 255)
        counts = np.zeros(256, np.int64)
        with rasterio.open(features) as src:
            if list(src.descriptions) != bundle["recipe"]["feature_names"]:
                raise ValueError("Feature names/order differ from model")
            profile = src.profile.copy()
            profile.update(count=1, dtype="uint8", nodata=0)
            total = math.ceil(src.width/src.block_shapes[0][1])*math.ceil(src.height/src.block_shapes[0][0])
            progress = Progress("Supervised prediction", total)
            with rasterio.open(out/"prediction.tif", "w", **profile) as dst:
                dst.write_colormap(1, palette)
                for completed, (_, window) in enumerate(src.block_windows(1), 1):
                    block = src.read(window=window, masked=True)
                    data = np.moveaxis(block.data, 0, -1)
                    valid = ~np.ma.getmaskarray(block).any(axis=0) & np.isfinite(data).all(axis=-1)
                    prediction = np.zeros(valid.shape, np.uint8)
                    if valid.any():
                        values = bundle["estimator"].predict(data[valid])
                        if set(map(int, np.unique(values)))-set(classes):
                            raise RuntimeError("Model returned an unknown class ID")
                        prediction[valid] = values.astype(np.uint8)
                        counts += np.bincount(values.astype(np.int64), minlength=256)
                    dst.write(prediction, 1, window=window)
                    progress.update(completed)
                dst.update_tags(description="Supervised semantic class IDs; 0=NoData", algorithm=bundle["algorithm"],
                                class_names=json.dumps({str(c): item["class_name"] for c, item in classes.items()}, ensure_ascii=False))
        with (out/"class_labels.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["cluster_id", "class_name", "pixel_count"])
            for code, item in classes.items():
                writer.writerow([code, item["class_name"], int(counts[code])])
        if sieve_area_m2:
            from sieve_clusters import sieve_classification
            report["sieve"] = sieve_classification(out/"prediction.tif", out, sieve_area_m2)
        report.update(complete=True, feature_metadata=metadata, valid_pixels=int(counts.sum()),
                      output="prediction.tif", pixel_counts={str(c): int(counts[c]) for c in classes},
                      elapsed_seconds=time.perf_counter()-start)
    finally:
        info_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prediction saved: {out/'prediction.tif'}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--dsm", type=Path, help="DSM for the new image, required for a DSM-trained model")
    region_group = parser.add_mutually_exclusive_group()
    region_group.add_argument("--bbox", type=float, nargs=4)
    region_group.add_argument("--aoi", type=Path)
    parser.add_argument("--layer")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--cache-days", type=float, default=7)
    parser.add_argument("--tile-limit", type=int, help="Override training recipe tile limit")
    parser.add_argument("--terrain-max-cells", type=int, help="Override training recipe terrain cell limit")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--allow-resolution-change", action="store_true")
    parser.add_argument("--sieve-area-m2", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    predict_image(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
