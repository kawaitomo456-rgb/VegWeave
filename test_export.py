"""Semantic raster/vector exports across all requested format combinations."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import fiona
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin
from affine import Affine

from export_classes import export_classes, read_names


def fixture(root, blank=False, encoding="utf-8-sig"):
    data = np.zeros((20, 24), np.uint8)
    data[2:10, 2:8] = 1
    data[2:10, 8:14] = 2
    data[4:6, 5:7] = 0                 # a hole must remain NoData
    data[12:16, 3:8] = 3
    data[12:16, 16:20] = 4             # disconnected patch of forest
    source = root/"clusters_sieved.tif"
    affine = from_origin(380000, 3950000, .5, .5)
    with rasterio.open(source, "w", driver="GTiff", width=24, height=20, count=1, dtype="uint8",
                       crs="EPSG:32654", transform=affine, nodata=0) as dst:
        dst.write(data, 1)
        dst.write_colormap(1, {0: (0, 0, 0, 0), 1: (10, 160, 40, 255), 2: (50, 200, 60, 255),
                              3: (200, 180, 20, 255), 4: (80, 120, 20, 255)})
    labels = root/"class_labels.csv"
    with labels.open("w", encoding=encoding, newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cluster_id", "class_name", "pixel_count"])
        for code, name in [(1, "樹林"), (2, "" if blank else " 樹林 "), (3, "草地"), (4, "樹林"), (5, "")]:
            writer.writerow([code, name, int((data == code).sum())])
    return source, labels, data, affine


class ExportTests(unittest.TestCase):
    def test_all_six_raster_vector_combinations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, labels, data, affine = fixture(root)
            expected = np.zeros_like(data)
            expected[np.isin(data, [1, 2, 4])] = 1
            expected[data == 3] = 2
            for raster_format in ("tif", "png"):
                for vector_format in ("geojson", "gpkg", "shp"):
                    with self.subTest(raster=raster_format, vector=vector_format):
                        out = root/f"{raster_format}_{vector_format}"
                        info = export_classes(source, labels, out, raster_format, vector_format)
                        self.assertTrue(info["complete"])
                        self.assertEqual(info["polygon_count"], 3)
                        self.assertEqual(len(info["classes"]), 2)
                        with rasterio.open(out/f"classified.{raster_format}") as raster:
                            np.testing.assert_array_equal(raster.read(1), expected)
                            self.assertEqual(raster.crs.to_epsg(), 32654)
                            self.assertTrue(raster.transform.almost_equals(affine))
                            self.assertEqual(raster.nodata, 0)
                            self.assertEqual(raster.colormap(1)[1][:3], (10, 160, 40))
                        with fiona.open(out/f"classified.{vector_format}") as vector:
                            self.assertEqual(len(vector), 3)
                            self.assertEqual(vector.crs.to_epsg(), 4326 if vector_format == "geojson" else 32654)
                            features = list(vector)
                            self.assertEqual({v["properties"]["class_name"] for v in features}, {"樹林", "草地"})
                            self.assertEqual(sum(v["properties"]["pixels"] for v in features), int((expected != 0).sum()))
                            self.assertAlmostEqual(sum(v["properties"]["area_m2"] for v in features), (expected != 0).sum()*.25)
                            forest = [v for v in features if v["properties"]["class_name"] == "樹林"]
                            self.assertTrue(any(len(v["geometry"]["coordinates"]) == 2 for v in forest))
                        if raster_format == "png":
                            self.assertTrue((out/"classified.pgw").exists())
                            self.assertTrue((out/"classified.prj").exists())
                            with Image.open(out/"classified.png") as image:
                                self.assertEqual(image.mode, "P")
                                np.testing.assert_array_equal(np.array(image), expected)
                        if vector_format == "shp":
                            for extension in ("shp", "shx", "dbf", "prj", "cpg"):
                                self.assertTrue((out/f"classified.{extension}").exists())
                        with (out/"class_mapping.csv").open(encoding="utf-8-sig", newline="") as f:
                            rows = list(csv.DictReader(f))
                            self.assertEqual(rows[0]["source_cluster_ids"], "1,2,4")
                        self.assertFalse(any(out.glob(".export_work_*")))
            with rasterio.open(source) as src:
                np.testing.assert_array_equal(src.read(1), data)

    def test_blank_names_require_explicit_policy_and_cp932(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, labels, data, _ = fixture(root, blank=True, encoding="cp932")
            self.assertEqual(read_names(labels)[1], "樹林")
            with self.assertRaisesRegex(ValueError, "Missing/blank.*2"):
                export_classes(source, labels, root/"error")
            self.assertFalse((root/"error").exists())
            info = export_classes(source, labels, root/"keep", unlabeled="keep")
            self.assertEqual({c["class_name"] for c in info["classes"]}, {"樹林", "草地", "cluster_2"})
            info = export_classes(source, labels, root/"nodata", unlabeled="nodata")
            with rasterio.open(root/"nodata/classified.tif") as src:
                mapped = src.read(1)
                self.assertTrue((mapped[data == 2] == 0).all())
            self.assertEqual(info["retained_pixels"], int(((data != 0) & (data != 2)).sum()))

    def test_duplicate_ids_and_shp_byte_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, labels, _, _ = fixture(root)
            with labels.open("a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow([1, "農地", 0])
            with self.assertRaisesRegex(ValueError, "unique"):
                read_names(labels)
            source, labels, _, _ = fixture(root)
            with labels.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["cluster_id", "class_name"])
                for code in range(1, 5):
                    writer.writerow([code, "樹"*100])
            with self.assertRaisesRegex(ValueError, "254 UTF-8 bytes"):
                export_classes(source, labels, root/"shp", vector_format="shp")
            info = export_classes(source, labels, root/"gpkg", vector_format="gpkg")
            self.assertEqual(len(info["classes"]), 1)

    def test_merged_region_crosses_io_blocks_and_rotated_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = np.zeros((16, 1040), np.uint8)
            data[4:12, 500:512] = 1
            data[4:12, 512:524] = 2
            source = root/"clusters.tif"
            affine = Affine(.5, .1, 380000, .15, -.5, 3950000)
            with rasterio.open(source, "w", driver="GTiff", width=1040, height=16, count=1, dtype="uint8",
                               crs="EPSG:32654", transform=affine, nodata=0, tiled=True, blockxsize=512, blockysize=16) as dst:
                dst.write(data, 1)
            labels = root/"names.csv"
            labels.write_text("cluster_id,class_name\n1,樹林\n2,樹林\n", encoding="utf-8")
            info = export_classes(source, labels, root/"out", vector_format="gpkg")
            self.assertEqual(info["polygon_count"], 1)
            self.assertEqual(info["retained_pixels"], 8*24)
            with fiona.open(root/"out/classified.gpkg") as vector:
                polygon = next(iter(vector))
                self.assertAlmostEqual(polygon["properties"]["area_m2"], 8*24*.265)


if __name__ == "__main__":
    unittest.main()
