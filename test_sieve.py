"""Area thresholds, NoData, connectivity and whole-raster region continuity."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

import classify_ortho
from sieve_clusters import pixel_area_info, sieve_classification


def write_classification(path, data, resolution=.5, crs="EPSG:32654"):
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0],
                       count=1, dtype="uint8", crs=crs, transform=from_origin(380000, 3950000, resolution, resolution), nodata=0) as dst:
        dst.write(data, 1)
        dst.write_colormap(1, {0: (0, 0, 0, 0), 1: (0, 200, 0, 255), 2: (200, 0, 0, 255)})


class SieveTests(unittest.TestCase):
    def test_strict_area_boundary_nodata_and_change_map(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = np.ones((32, 32), np.uint8)
            data[5, 5] = 2                     # .25 m2 -> remove
            data[10:12, 10:12] = 3             # exactly 1 m2 -> keep
            data[20, 20:23] = 4                # .75 m2 -> remove
            data[:3, :3] = 0
            data[1, 1] = 5                     # isolated by NoData -> keep
            source = root/"clusters.tif"
            write_classification(source, data)
            info = sieve_classification(source, root/"out", 1)
            with rasterio.open(root/"out/clusters_sieved.tif") as src:
                result = src.read(1)
                self.assertEqual(src.crs.to_epsg(), 32654)
                self.assertEqual(src.colormap(1)[1], (0, 200, 0, 255))
            self.assertEqual(int(result[5, 5]), 1)
            self.assertTrue((result[10:12, 10:12] == 3).all())
            self.assertTrue((result[20, 20:23] == 1).all())
            self.assertEqual(int(result[1, 1]), 5)
            np.testing.assert_array_equal(result == 0, data == 0)
            with rasterio.open(source) as src:
                np.testing.assert_array_equal(src.read(1), data)
            with rasterio.open(root/"out/sieve_changes.tif") as src:
                changes = src.read(1)
                self.assertEqual(src.nodata, 255)
                self.assertTrue((changes[data == 0] == 255).all())
                self.assertEqual(int((changes == 1).sum()), 4)
            self.assertEqual(info["minimum_pixels_to_keep"], 4)
            self.assertEqual(info["changed_pixels"], 4)
            self.assertTrue(info["complete"])
            self.assertFalse(any((root/"out").glob(".sieve_work_*")))

    def test_diagonal_connectivity_and_tile_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = np.ones((32, 1040), np.uint8)
            data[4, 4] = data[5, 5] = 2
            source = root/"clusters.tif"
            write_classification(source, data, resolution=1)
            for connectivity in (4, 8):
                out = root/f"c{connectivity}"
                sieve_classification(source, out, 2, connectivity)
                with rasterio.open(out/"clusters_sieved.tif") as src:
                    self.assertEqual(int(src.read(1)[4, 4]), 1 if connectivity == 4 else 2)
            data[10:14, 510:514] = 3             # spans 512-pixel output block boundary
            write_classification(source, data, resolution=1)
            sieve_classification(source, root/"boundary", 12)
            with rasterio.open(root/"boundary/clusters_sieved.tif") as src:
                self.assertTrue((src.read(1)[10:14, 510:514] == 3).all())

    def test_noninteger_pixel_threshold_and_geographic_area(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = np.ones((30, 30), np.uint8)
            data[4, 4:9] = 2                   # 5*.36=1.8 < 2 -> remove
            data[10, 4:10] = 3                 # 6*.36=2.16 >= 2 -> keep
            source = root/"clusters.tif"
            write_classification(source, data, resolution=.6)
            info = sieve_classification(source, root/"out", 2)
            self.assertEqual(info["minimum_pixels_to_keep"], 6)
            with rasterio.open(root/"out/clusters_sieved.tif") as src:
                self.assertTrue((src.read(1)[4, 4:9] == 1).all())
                self.assertTrue((src.read(1)[10, 4:10] == 3).all())
            geographic = root/"geographic.tif"
            with rasterio.open(geographic, "w", driver="GTiff", width=30, height=30, count=1, dtype="uint8",
                               crs="EPSG:4326", transform=from_origin(139.76, 35.68, .00001, .00001), nodata=0) as dst:
                dst.write(data, 1)
            with rasterio.open(geographic) as src:
                area = pixel_area_info(src)
                self.assertEqual(area["method"], "local_utm_estimate_at_raster_centre")
                self.assertTrue(.9 < area["pixel_area_m2"] < 1.2)

    def test_integrated_classification_preserves_original_and_records_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/"rgb.tif"
            rgb = np.random.default_rng(3).integers(20, 220, (3, 64, 64), dtype=np.uint8)
            with rasterio.open(image, "w", driver="GTiff", width=64, height=64, count=3, dtype="uint8",
                               crs="EPSG:32654", transform=from_origin(380000, 3950000, .5, .5)) as dst:
                dst.write(rgb)
            out = root/"result"
            cmd = ["classify_ortho.py", str(image), "--features", "rgb", "--clusters", "3", "--sieve-area-m2", "1", "--out", str(out)]
            with patch.object(sys, "argv", cmd):
                classify_ortho.main()
            self.assertTrue((out/"clusters.tif").exists())
            self.assertTrue((out/"clusters_sieved.tif").exists())
            info = json.loads((out/"run_info.json").read_text(encoding="utf-8"))
            self.assertTrue(info["sieve"]["complete"])
            self.assertTrue((out/"sieve_counts.csv").exists())


if __name__ == "__main__":
    unittest.main()
