"""Tune RF/SVM/LightGBM using named rasters or polygons and spatial holdout/CV."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
import rasterio
from rasterio.windows import Window
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV

from feature_engine import local_metric_geometry
from runtime_utils import Progress
from supervised_core import ClassReservoir, estimator_and_space, feature_code_hash, read_classes, recipe_from_config, spatial_split
from supervised_io import teacher_raster


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def train_model(features, labels, feature_config, classes, out, algorithm="rf", samples_per_class=None,
                trials=20, cv=3, spatial_block_m=200, buffer_m=None, test_fraction=.2, seed=42, jobs=1,
                label_layer=None, class_field="class_id", no_plots=False):
    out = Path(out)
    if out.exists():
        raise ValueError("Use a new output directory")
    if algorithm not in ("rf", "svm", "lightgbm") or trials < 1 or cv < 2 or jobs == 0:
        raise ValueError("Invalid algorithm/trials/CV/jobs")
    samples_per_class = samples_per_class if samples_per_class is not None else (500 if algorithm == "svm" else 2000)
    if samples_per_class < 10 or not math.isfinite(spatial_block_m) or spatial_block_m <= 0 or not 0 < test_fraction < .5:
        raise ValueError("Need >=10 samples/class, positive spatial block and test fraction between 0 and .5")
    config = json.loads(Path(feature_config).read_text(encoding="utf-8"))
    recipe = recipe_from_config(config)
    class_map = read_classes(classes)
    names = recipe["feature_names"]
    weights = recipe.get("feature_weights", [1.0]*len(names))
    if len(weights) != len(names):
        raise ValueError("Feature weight count differs from feature names")
    if buffer_m is None:
        buffer_m = 10.0
        if set(recipe["features"]) & {"texture", "edge"}:
            buffer_m = max(buffer_m, max(recipe["image_windows"])/2)
        if set(recipe["features"]) & {"terrain", "curvature"}:
            buffer_m = max(buffer_m, max(recipe["terrain_windows"])/2 + 2*recipe["terrain_resolution"])
        if "curvature" in recipe["features"]:
            buffer_m = max(buffer_m, 7*recipe["terrain_resolution"])
    if not math.isfinite(buffer_m) or buffer_m < 0 or 2*buffer_m >= spatial_block_m:
        raise ValueError("--buffer-m must be nonnegative and less than half --spatial-block-m")
    out.mkdir(parents=True)
    started = time.perf_counter()
    sampler = ClassReservoir(samples_per_class, seed)
    seen, eligible = np.zeros(256, np.int64), np.zeros(256, np.int64)
    with rasterio.open(features) as source:
        if source.count != len(names) or list(source.descriptions) != names:
            raise ValueError("features.tif bands/names/order differ from the supplied run_info.json")
        crs, dx, dy, bounds = local_metric_geometry(source, Window(0, 0, source.width, source.height), recipe.get("terrain_crs"))
        aligned = teacher_raster(labels, source, out, class_map, label_layer, class_field)
        progress = Progress("Collect supervised samples", len(list(source.block_windows(1))) if source.width*source.height < 1000000 else
                            math.ceil(source.width/source.block_shapes[0][1])*math.ceil(source.height/source.block_shapes[0][0]))
        with rasterio.open(aligned) as teacher:
            for completed, (_, window) in enumerate(source.block_windows(1), 1):
                block = source.read(window=window, masked=True)
                data = np.moveaxis(block.data, 0, -1)
                targets = teacher.read(1, window=window, masked=True).filled(0)
                seen += np.bincount(targets.ravel(), minlength=256)
                unknown = set(map(int, np.unique(targets)))-set(class_map)-{0}
                if unknown:
                    raise ValueError(f"Teacher has class IDs absent from class_mapping.csv: {sorted(unknown)}")
                valid = (targets != 0) & ~np.ma.getmaskarray(block).any(axis=0) & np.isfinite(data).all(axis=2)
                rows, cols = np.mgrid[int(window.row_off):int(window.row_off+window.height), int(window.col_off):int(window.col_off+window.width)]
                row_dist = ((rows+.5)*dy) % spatial_block_m
                col_dist = ((cols+.5)*dx) % spatial_block_m
                valid &= (np.minimum(row_dist, spatial_block_m-row_dist) >= buffer_m) & (np.minimum(col_dist, spatial_block_m-col_dist) >= buffer_m)
                eligible += np.bincount(targets[valid], minlength=256)
                sampler.update(data[valid], targets[valid], rows[valid], cols[valid])
                progress.update(completed)
        missing = [int(c) for c in np.flatnonzero(seen) if c != 0 and eligible[c] == 0]
        if missing:
            raise ValueError(f"No valid feature samples remain for classes {missing}. Inspect NoData and spatial buffer.")
        X, y, rows, cols = sampler.arrays()
        columns_of_blocks = max(1, math.ceil(source.width*dx/spatial_block_m))
        groups = (np.floor((rows+.5)*dy/spatial_block_m).astype(np.int64)*columns_of_blocks +
                  np.floor((cols+.5)*dx/spatial_block_m).astype(np.int64))
    dev, test, splits = spatial_split(y, groups, cv, test_fraction, seed)
    ids = sorted(map(int, np.unique(y)))
    mapping = {code: class_map[code] for code in ids}
    print(f"Training {algorithm}: {len(dev):,} development samples, {len(test):,} held-out test samples; "
          f"{trials} parameter trials x {cv} spatial CV folds. Score=macro F1.", flush=True)
    estimator, space = estimator_and_space(algorithm, seed, names, weights, tuple(recipe.get("clip_percentiles", [.5, 99.5])))
    search = RandomizedSearchCV(estimator, space, n_iter=trials, cv=splits,
        scoring=make_scorer(f1_score, average="macro", zero_division=0), n_jobs=jobs, pre_dispatch="n_jobs",
        random_state=seed, refit=True, error_score="raise", verbose=2)
    search.fit(X[dev], y[dev])
    predicted = search.best_estimator_.predict(X[test])
    metrics = {"accuracy": accuracy_score(y[test], predicted), "balanced_accuracy": balanced_accuracy_score(y[test], predicted),
               "macro_f1": f1_score(y[test], predicted, average="macro", zero_division=0),
               "classification_report": classification_report(y[test], predicted, labels=ids,
                    target_names=[f"{c}:{mapping[c]['class_name']}" for c in ids], output_dict=True, zero_division=0),
               "test_type": "Held-out spatial blocks of class-capped pixel sample; not an area-weighted accuracy estimate"}
    bundle = {"format_version": 1, "algorithm": algorithm, "estimator": search.best_estimator_,
              "recipe": recipe, "classes": mapping, "feature_code_hash": feature_code_hash(),
              "training_pixel_m": [dx, dy], "metrics": metrics, "seed": seed}
    import sklearn
    bundle["versions"] = {"sklearn": sklearn.__version__, "numpy": np.__version__, "rasterio": rasterio.__version__}
    if algorithm == "lightgbm":
        import lightgbm
        bundle["versions"]["lightgbm"] = lightgbm.__version__
    joblib.dump(bundle, out/"model.joblib", compress=3)
    matrix = confusion_matrix(y[test], predicted, labels=ids)
    with (out/"confusion_matrix.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_class_id", "true_class_name", *[f"pred_{c}" for c in ids]])
        for code, row in zip(ids, matrix):
            writer.writerow([code, mapping[code]["class_name"], *map(int, row)])
    with (out/"tuning_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "mean_cv_macro_f1", "std_cv_macro_f1", "mean_fit_seconds", "parameters"])
        results = search.cv_results_
        for index in np.argsort(results["rank_test_score"]):
            writer.writerow([int(results["rank_test_score"][index]), results["mean_test_score"][index], results["std_test_score"][index],
                             results["mean_fit_time"][index], json.dumps(results["params"][index], default=json_value)])
    split_labels = np.full(len(y), "development", dtype=object)
    split_labels[test] = "test"
    fold_ids = np.full(len(y), -1)
    for index, (_, validation) in enumerate(splits):
        fold_ids[dev[validation]] = index
    with (out/"sample_locations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "class_id", "spatial_group", "split", "cv_validation_fold"])
        writer.writerows(zip(map(int, rows), map(int, cols), map(int, y), map(int, groups), split_labels, map(int, fold_ids)))
    classifier = search.best_estimator_.named_steps["clf"]
    if hasattr(classifier, "feature_importances_"):
        with (out/"feature_importance.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["feature", "importance"])
            writer.writerows(zip(names, map(float, classifier.feature_importances_)))
    info = {"complete": True, "algorithm": algorithm, "best_parameters": search.best_params_, "best_cv_macro_f1": search.best_score_,
            "metrics": metrics, "recipe": recipe, "versions": bundle["versions"], "feature_code_hash": bundle["feature_code_hash"],
            "features": str(Path(features).resolve()), "labels": str(Path(labels).resolve()),
            "feature_config": str(Path(feature_config).resolve()), "class_mapping": str(Path(classes).resolve()),
            "label_layer": label_layer, "class_field": class_field, "trials": trials, "seed": seed, "jobs": jobs,
            "classes": mapping, "samples_per_class_limit": samples_per_class,
            "eligible_pixels_per_class": {c: int(eligible[c]) for c in ids}, "development_samples": len(dev), "test_samples": len(test),
            "spatial_block_m": spatial_block_m, "buffer_m": buffer_m, "cv_folds": cv,
            "development_groups": list(map(int, np.unique(groups[dev]))), "test_groups": list(map(int, np.unique(groups[test]))),
            "training_pixel_m": [dx, dy], "elapsed_seconds": time.perf_counter()-started,
            "note": "Model is refit on development samples only. Held-out test pixels are not used in tuning or model fitting. "
                    "Scores measure agreement with provided labels, which may contain unsupervised classification errors."}
    (out/"training_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=json_value), encoding="utf-8")
    if not no_plots:
        from plot_evaluation import plot_evaluation
        plot_evaluation(out)
    print(f"Model saved: {out/'model.joblib'}; held-out macro F1={metrics['macro_f1']:.4f}", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="Semantic classified.tif/png or labelled GPKG polygons")
    parser.add_argument("--feature-config", type=Path, required=True, help="Original classification run_info.json")
    parser.add_argument("--classes", type=Path, required=True, help="Semantic class_mapping.csv")
    parser.add_argument("--algorithm", choices=["rf", "svm", "lightgbm"], default="rf")
    parser.add_argument("--samples-per-class", type=int)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--spatial-block-m", type=float, default=200)
    parser.add_argument("--buffer-m", type=float)
    parser.add_argument("--test-fraction", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--label-layer")
    parser.add_argument("--class-field", default="class_id")
    parser.add_argument("--no-plots", action="store_true", help="Skip evaluation graphs; JSON/CSV results are still saved")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train_model(**vars(args))


if __name__ == "__main__":
    main()
