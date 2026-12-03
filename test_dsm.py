"""DSM alignment, masking, optional usage and supervised recipe replay."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.windows import Window

import classify_ortho
from feature_engine import aligned_dsm
from supervised_core import recipe_from_config, feature_code_compatible, feature_code_hash
from supervised_io import generate_features


def write_raster(path, array, transform, crs="EPSG:32654", nodata=None, unit=None):
    if array.ndim == 2:
        array = array[None]
    with rasterio.open(path, "w", driver="GTiff", width=array.shape[2], height=array.shape[1],
            count=len(array), dtype=array.dtype, crs=crs, transform=transform, nodata=nodata) as dst:
        dst.write(array)
        if unit:
            dst.set_band_unit(1, unit)


def fixture(root):
    grid = from_origin(380000, 3950000, 1, 1)
    rng = np.random.default_rng(28)
    rgb = rng.integers(80, 180, (3, 64, 64), dtype=np.uint8)
    image = root/"image.tif"
    write_raster(image, rgb, grid, nodata=0)
    yy, xx = np.mgrid[:32, :32]
    z = (100 + .2*(2*xx+1) + .1*(2*yy+1)).astype("float32")
    dsm = root/"DSM.tif"
    write_raster(dsm, z, from_origin(380000, 3950000, 2, 2), nodata=-32767, unit="metre")
    return image, dsm


def cluster(image, dsm, target, features="rgb,dsm", block_size=256):
    args = ["cluster", str(image), "--features", features, "--clusters", "2", "--samples", "300",
            "--block-size", str(block_size), "--out", str(target)]
    if dsm:
        args += ["--dsm", str(dsm)]
    with patch.object(sys, "argv", args), patch("gsi_dem.TileClient", side_effect=AssertionError("Unexpected GSI download")):
        classify_ortho.main()
    return json.loads((target/"run_info.json").read_text(encoding="utf-8"))


class DSMTests(unittest.TestCase):
    def test_bilinear_plane_alignment_block_invariance_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, dsm = fixture(root)
            config = cluster(image, dsm, root/"first", block_size=16)
            self.assertEqual(config["feature_names"], ["red", "green", "blue", "dsm_elevation_m"])
            self.assertFalse(config["with_dem"])
            with rasterio.open(root/"first/features.tif") as src:
                data = src.read()
                self.assertEqual(src.crs.to_epsg(), 32654)
                self.assertEqual(src.shape, (64, 64))
                yy, xx = np.mgrid[:64, :64]
                expected = 100 + .2*(xx+.5) + .1*(yy+.5)
                np.testing.assert_allclose(data[3, 2:-2, 2:-2], expected[2:-2, 2:-2], atol=2e-5)
            replay = root/"replay"
            replay.mkdir()
            recipe = recipe_from_config(config)
            self.assertNotIn("dsm", recipe)  # Input paths are not model features.
            path, metadata = generate_features(image, recipe, replay, dsm=dsm, block_size=32)
            with rasterio.open(path) as src:
                np.testing.assert_array_equal(src.read(), data)
            self.assertEqual(metadata["dsm"]["resampling"], "bilinear")
            with self.assertRaisesRegex(ValueError, "requires a --dsm"):
                generate_features(image, recipe, root/"missing")

    def test_nodata_partial_coverage_and_no_zero_fill(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, _ = fixture(root)
            z = np.full((32, 32), 120, "float32")
            z[10:20, 10:20] = -32767
            dsm = root/"partial.tif"
            write_raster(dsm, z, from_origin(380000, 3950000, 1, 1), nodata=-32767)
            cluster(image, dsm, root/"out")
            with rasterio.open(root/"out/features.tif") as src:
                a = src.read(4, masked=True)
                self.assertTrue(a.mask[15, 15])
                self.assertTrue(a.mask[40:, :].all())
                self.assertEqual(float(a[2, 2]), 120)
            with rasterio.open(root/"out/clusters.tif") as src:
                labels = src.read(1)
                self.assertEqual(int(labels[15, 15]), 0)
                self.assertTrue((labels[40:, :] == 0).all())
                self.assertGreater(int(labels[2, 2]), 0)

    def test_reprojection_geographic_dsm_and_crop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, dsm = fixture(root)
            geographic = root/"wgs84.tif"
            with rasterio.open(dsm) as src:
                transform, width, height = calculate_default_transform(src.crs, "EPSG:4326", src.width, src.height, *src.bounds)
                data = np.full((height, width), -32767, "float32")
                reproject(src.read(1), data, src_crs=src.crs, src_transform=src.transform,
                    dst_crs="EPSG:4326", dst_transform=transform, src_nodata=-32767, dst_nodata=-32767,
                    resampling=Resampling.bilinear)
            write_raster(geographic, data, transform, crs="EPSG:4326", nodata=-32767)
            with rasterio.open(image) as src, ExitStack() as resources:
                crop = Window(16, 16, 32, 32)
                aligned, meta = aligned_dsm(geographic, src, crop, resources)
                self.assertEqual(aligned.shape, (32, 32))
                self.assertEqual(aligned.transform, src.window_transform(crop))
                values = aligned.read(1, masked=True)
                self.assertGreater(values.count(), 900)
                self.assertAlmostEqual(float(values[16, 16]), 109.75, delta=.1)

    def test_invalid_dsm_crs_units_overlap_and_missing_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, dsm = fixture(root)
            for filename, crs, grid, unit, message in (
                ("no_crs.tif", None, from_origin(380000, 3950000, 1, 1), None, "georeferenced"),
                ("feet.tif", "EPSG:32654", from_origin(380000, 3950000, 1, 1), "ft", "metres"),
                ("far.tif", "EPSG:32654", from_origin(380100, 3950100, 1, 1), None, "does not overlap")):
                path = root/filename
                write_raster(path, np.ones((16, 16), "float32"), grid, crs=crs, unit=unit)
                with rasterio.open(image) as src, ExitStack() as resources:
                    with self.assertRaisesRegex(ValueError, message):
                        aligned_dsm(path, src, Window(0, 0, 64, 64), resources)
            with patch.object(sys, "argv", ["cluster", str(image), "--features", "rgb,dsm", "--out", str(root/"out")]):
                with self.assertRaises(SystemExit):
                    classify_ortho.arguments()

    def test_dsm_models_all_three_algorithms_require_new_dsm(self):
        from train_model import train_model
        from predict_image import predict_image
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, dsm = fixture(root)
            cluster(image, dsm, root/"cluster")
            yy, xx = np.mgrid[:64, :64]
            truth = np.where(.2*(xx+.5)+.1*(yy+.5) < 9.6, 1, 2).astype("uint8")
            teacher = root/"teacher.tif"
            write_raster(teacher, truth, from_origin(380000, 3950000, 1, 1), nodata=0)
            mapping = root/"names.csv"
            mapping.write_text("class_id,class_name\n1,低標高\n2,高標高\n", encoding="utf-8-sig")
            new_image, new_dsm = root/"new_image.tif", root/"new_dsm.tif"
            with rasterio.open(image) as src:
                write_raster(new_image, src.read(), from_origin(380100, 3950100, 1, 1), nodata=0)
            with rasterio.open(dsm) as src:
                write_raster(new_dsm, src.read(1), from_origin(380100, 3950100, 2, 2), nodata=-32767)
            for algorithm in ("rf", "svm", "lightgbm"):
                model = root/algorithm
                train_model(root/"cluster/features.tif", teacher, root/"cluster/run_info.json", mapping,
                    model, algorithm=algorithm, samples_per_class=160, trials=1, cv=2, spatial_block_m=8, buffer_m=0, no_plots=True)
                with self.assertRaisesRegex(ValueError, "trained with DSM"):
                    predict_image(model/"model.joblib", new_image, root/f"missing_{algorithm}")
                report = predict_image(model/"model.joblib", new_image, root/f"pred_{algorithm}", dsm=new_dsm)
                self.assertTrue(report["complete"])
                self.assertEqual(report["feature_metadata"]["dsm"]["path"], str(new_dsm.resolve()))
                with rasterio.open(root/f"pred_{algorithm}/prediction.tif") as src:
                    self.assertGreater((src.read(1) == truth).mean(), .85)

    def test_gui_dsm_opt_in_arguments_and_legacy_hash(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from gui_app import TaskForm
        from gui_jobs import defaults, build_arguments
        app = QApplication.instance() or QApplication([])
        form = TaskForm("cluster")
        self.assertFalse(form.rows["dsm"].isEnabled())
        values = defaults("cluster")
        values.update(image="image.tif", out="out", dsm="absent.tif", features=["rgb"])
        self.assertNotIn("--dsm", build_arguments("cluster", values, validate_paths=False))
        values.update(features=["rgb", "dsm"], dsm="")
        with self.assertRaisesRegex(ValueError, "DSM"):
            build_arguments("cluster", values, validate_paths=False)
        values["dsm"] = "surface.tif"
        form.apply_values(values)
        self.assertTrue(form.rows["dsm"].isEnabled())
        args = build_arguments("cluster", values, validate_paths=False)
        self.assertEqual(args[args.index("--dsm")+1], "surface.tif")
        form.close()
        legacy = "94c66b08847e62eebfdfe855e8ff346625cec04207bd7e1703a71e96955546e4"
        self.assertTrue(feature_code_compatible(legacy, {"features": ["rgb", "terrain"]}))
        self.assertFalse(feature_code_compatible(legacy, {"features": ["rgb", "dsm"]}))
        self.assertTrue(feature_code_compatible(feature_code_hash(), {"features": ["dsm"]}))
        self.assertFalse(feature_code_compatible("unknown", {"features": ["rgb"]}))


if __name__ == "__main__":
    unittest.main()
