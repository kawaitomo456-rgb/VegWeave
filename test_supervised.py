"""End-to-end training, tuning, spatial evaluation and new-image inference."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin

import classify_ortho
from export_classes import export_classes
from predict_image import predict_image
from supervised_core import FeatureTransform, spatial_split
from supervised_core import recipe_from_config, read_classes
from supervised_io import generate_features, teacher_raster
from test_dem import png
from train_model import train_model


def fixture(root):
    labels = np.where(np.indices((64, 64))[1] < 32, 1, 2).astype(np.uint8)
    labels[:2] = labels[-2:] = 0
    labels[:, :2] = labels[:, -2:] = 0
    rng = np.random.default_rng(8)
    rgb = np.empty((3, 64, 64), np.uint8)
    for band, base in enumerate((np.where(labels == 1, 200, 40), np.where(labels == 1, 40, 200), np.full(labels.shape, 60))):
        rgb[band] = np.clip(base+rng.integers(-15, 16, labels.shape), 1, 255)
    rgb[:, labels == 0] = 0
    affine = from_origin(380000, 3950000, 1, 1)
    image, new_image, teacher = root/"image.tif", root/"new_image.tif", root/"classified.tif"
    for path, data, trans in ((image, rgb, affine), (new_image, rgb, from_origin(380100, 3950100, 1, 1)), (teacher, labels[None], affine)):
        with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=len(data), dtype="uint8",
                           crs="EPSG:32654", transform=trans, nodata=0) as dst:
            dst.write(data)
    config_out = root/"unsupervised"
    with patch.object(sys, "argv", ["classify_ortho.py", str(image), "--features", "rgb", "--clusters", "2", "--samples", "200", "--out", str(config_out)]):
        classify_ortho.main()
    mapping = root/"class_mapping.csv"
    mapping.write_text("class_id,class_name,color_hex\n1,樹林,#008000\n2,草地,#A0D020\n", encoding="utf-8-sig")
    return config_out, teacher, mapping, new_image, labels


class SupervisedTests(unittest.TestCase):
    def test_saved_results_normalize_by_true_class_and_plot_without_model(self):
        from plot_evaluation import plot_evaluation
        from sklearn.metrics import classification_report, accuracy_score, f1_score
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            true = [1]*10 + [2]*20
            predicted = [1]*9 + [2] + [1]*4 + [2]*16
            info = {"complete": True, "algorithm": "svm", "metrics": {
                "accuracy": accuracy_score(true, predicted), "macro_f1": f1_score(true, predicted, average="macro"),
                "classification_report": classification_report(true, predicted, target_names=["1:樹林", "2:草地"], output_dict=True)}}
            (root/"training_info.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
            (root/"confusion_matrix.csv").write_text("true_class_id,true_class_name,pred_1,pred_2\n1,樹林,9,1\n2,草地,4,16\n", encoding="utf-8-sig")
            (root/"tuning_results.csv").write_text("rank,mean_cv_macro_f1,std_cv_macro_f1\n1,0.8,0.05\n", encoding="utf-8-sig")
            paths = plot_evaluation(root)
            self.assertEqual(len(paths), 8)
            svg = (root/"evaluation_plots/confusion_normalized.svg").read_text(encoding="utf-8")
            for percentage in ("90.0%", "10.0%", "20.0%", "80.0%"):
                self.assertIn(percentage, svg)
            self.assertFalse((root/"model.joblib").exists())

    def test_all_three_algorithms_tune_and_predict_new_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config, teacher, mapping, image, truth = fixture(root)
            for algorithm in ("rf", "svm", "lightgbm"):
                with self.subTest(algorithm=algorithm):
                    model_dir = root/algorithm
                    info = train_model(config/"features.tif", teacher, config/"run_info.json", mapping, model_dir,
                                       algorithm=algorithm, samples_per_class=140, trials=1, cv=2, spatial_block_m=8, buffer_m=0)
                    self.assertGreater(info["metrics"]["macro_f1"], .9)
                    self.assertFalse(set(info["development_groups"]) & set(info["test_groups"]))
                    self.assertTrue((model_dir/"tuning_results.csv").exists())
                    from PIL import Image
                    from plot_evaluation import plot_evaluation
                    import hashlib
                    plots = model_dir/"evaluation_plots"
                    expected = ["confusion_counts", "confusion_normalized", "class_scores", "tuning_scores"]
                    if algorithm != "svm":
                        expected.append("feature_importance")
                    for name in expected:
                        with Image.open(plots/f"{name}.png") as graph:
                            graph.load()
                            self.assertGreater(graph.width, 500)
                            self.assertGreater(graph.height, 500)
                        self.assertIn("<svg", (plots/f"{name}.svg").read_text(encoding="utf-8"))
                    self.assertEqual((plots/"feature_importance.png").exists(), algorithm != "svm")
                    if algorithm == "rf":
                        digest = hashlib.sha256((model_dir/"model.joblib").read_bytes()).hexdigest()
                        generated = plot_evaluation(model_dir, root/"plots_only")
                        self.assertEqual(len(generated), 10)
                        self.assertEqual(digest, hashlib.sha256((model_dir/"model.joblib").read_bytes()).hexdigest())
                    with (model_dir/"sample_locations.csv").open(encoding="utf-8-sig", newline="") as f:
                        rows = list(csv.DictReader(f))
                    for group in {v["spatial_group"] for v in rows}:
                        selected = [v for v in rows if v["spatial_group"] == group]
                        self.assertEqual(len({v["split"] for v in selected}), 1)
                        self.assertEqual(len({v["cv_validation_fold"] for v in selected}), 1)
                    output = root/f"predict_{algorithm}"
                    report = predict_image(model_dir/"model.joblib", image, output)
                    self.assertTrue(report["complete"])
                    with rasterio.open(output/"prediction.tif") as predicted:
                        data = predicted.read(1)
                        self.assertTrue((data[truth == 0] == 0).all())
                        self.assertGreater(float((data[truth != 0] == truth[truth != 0]).mean()), .95)
                        self.assertEqual(predicted.transform.c, 380100)
                    self.assertTrue((output/"class_labels.csv").exists())

    def test_gpkg_teacher_and_grid_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config, teacher, mapping, image, truth = fixture(root)
            names = root/"names.csv"
            names.write_text("cluster_id,class_name\n1,樹林\n2,草地\n", encoding="utf-8")
            exported = root/"export"
            export_classes(teacher, names, exported, vector_format="gpkg")
            info = train_model(config/"features.tif", exported/"classified.gpkg", config/"run_info.json", mapping, root/"vector_model",
                               samples_per_class=100, trials=1, cv=2, spatial_block_m=8, buffer_m=0, label_layer="classified")
            self.assertTrue(info["complete"])
            with rasterio.open(root/"vector_model/teacher_labels.tif") as src:
                np.testing.assert_array_equal(src.read(1), truth)
            named_out = root/"name_field"
            named_out.mkdir()
            with rasterio.open(config/"features.tif") as source:
                named_teacher = teacher_raster(exported/"classified.gpkg", source, named_out, read_classes(mapping),
                                               layer="classified", class_field="class_name")
            with rasterio.open(named_teacher) as src:
                np.testing.assert_array_equal(src.read(1), truth)
            with self.assertRaisesRegex(ValueError, "same CRS, grid and extent"):
                train_model(config/"features.tif", image, config/"run_info.json", mapping, root/"bad_grid", trials=1)

    def test_preprocessing_does_not_fit_on_test_and_spatial_rejection(self):
        transformer = FeatureTransform(["red", "green"], [1, 1], (0, 100)).fit(np.array([[1., 2], [3., 4]]))
        old_mean = transformer.scaler_.mean_.copy()
        transformer.transform(np.array([[100000., 100000.]]))
        np.testing.assert_array_equal(transformer.scaler_.mean_, old_mean)
        np.testing.assert_array_equal(transformer.upper_, [3, 4])
        with self.assertRaisesRegex(ValueError, "[Tt]oo few spatial blocks"):
            spatial_split(np.array([1, 1, 2, 2]), np.array([0, 0, 1, 1]), folds=2)

    def test_replays_all_features_with_dem_without_clustering(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/"image.tif"
            rgb = np.random.default_rng(30).integers(20, 220, (3, 64, 64), dtype=np.uint8)
            with rasterio.open(image, "w", driver="GTiff", width=64, height=64, count=3, dtype="uint8",
                               crs="EPSG:32654", transform=from_origin(380000, 3950000, .5, .5)) as dst:
                dst.write(rgb)
            original = root/"original"
            cmd = ["classify_ortho.py", str(image), "--features", "rgb,hsv,vegetation,texture,edge,elevation,terrain,curvature",
                   "--clusters", "3", "--samples", "100", "--out", str(original)]
            with patch("gsi_dem.TileClient._download", return_value=png(np.full((256, 256), 20.))), patch.object(sys, "argv", cmd):
                classify_ortho.main()
            recipe = recipe_from_config(json.loads((original/"run_info.json").read_text(encoding="utf-8")))
            target = root/"replay"
            target.mkdir()
            with patch("gsi_dem.TileClient._download", side_effect=AssertionError("Must reuse DEM cache")):
                replay, metadata = generate_features(image, recipe, target)
            with rasterio.open(original/"features.tif") as a, rasterio.open(replay) as b:
                self.assertEqual(a.descriptions, b.descriptions)
                np.testing.assert_allclose(a.read(), b.read(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
