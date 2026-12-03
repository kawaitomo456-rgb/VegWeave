"""Selection, per-pixel fallback, and matching image/terrain policies."""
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
import gsi_dem
from test_dem import coordinates, png


class SelectionTests(unittest.TestCase):
    def test_dem1a_partial_missing_falls_back_per_pixel(self):
        one = np.full((256, 256), np.nan)
        one[0, 0] = 10
        five = np.full((256, 256), 20.)
        five[0, 2] = np.nan
        class Fake:
            dem_source = "DEM1A"
            def get(self, layer, z, x, y):
                assert (layer, z) in (("dem1a_png", 17), ("dem5a_png", 15))
                return one if layer == "dem1a_png" else five
        mx, my = coordinates(116000, 51000, [0, 4, 8], [0, 0, 0])
        heights, source = gsi_dem.sample_elevation(Fake(), mx, my)
        np.testing.assert_allclose(heights, [10, 20, np.nan], equal_nan=True)
        np.testing.assert_array_equal(source, [1, 5, 0])

    def test_whole_dem1a_tile_absent_and_both_absent(self):
        class Fake:
            dem_source = "DEM1A"
            def __init__(self, five):
                self.five = five
            def get(self, layer, z, x, y):
                return None if layer == "dem1a_png" else self.five
        mx, my = coordinates(116000, 51000, [0], [0])
        h, s = gsi_dem.sample_elevation(Fake(np.full((256, 256), 20.)), mx, my)
        np.testing.assert_array_equal(s, [5])
        h, s = gsi_dem.sample_elevation(Fake(None), mx, my)
        self.assertTrue(np.isnan(h).all())
        np.testing.assert_array_equal(s, [0])

    def test_complete_dem1a_does_not_request_dem5a(self):
        class Fake:
            dem_source = "DEM1A"
            def get(self, layer, z, x, y):
                assert layer == "dem1a_png" and z == 17
                return np.full((256, 256), 10.)
        mx, my = coordinates(116000, 51000, [0], [0])
        h, s = gsi_dem.sample_elevation(Fake(), mx, my)
        np.testing.assert_array_equal(s, [1])

    def test_dem5a_mode_never_requests_dem1a(self):
        class Fake:
            dem_source = "DEM5A"
            def get(self, layer, z, x, y):
                assert layer == "dem5a_png" and z == 15
                return None
        mx, my = coordinates(116000, 51000, [0], [0])
        h, s = gsi_dem.sample_elevation(Fake(), mx, my)
        self.assertTrue(np.isnan(h).all())
        np.testing.assert_array_equal(s, [0])

    def test_pipeline_both_modes_use_same_policy_for_terrain_and_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/"image.tif"
            resolution = 2*gsi_dem.HALF_WORLD / ((1 << 17)*256)
            left = (116000*256+128)*resolution-gsi_dem.HALF_WORLD
            top = gsi_dem.HALF_WORLD-(51000*256+128)*resolution
            rgb = np.random.default_rng(88).integers(20, 220, (3, 32, 32), dtype=np.uint8)
            with rasterio.open(image, "w", driver="GTiff", width=32, height=32, count=3,
                               crs="EPSG:3857", transform=from_origin(left, top, resolution, resolution), dtype="uint8") as dst:
                dst.write(rgb)
            one = np.full((256, 256), np.nan)
            one[:, :144] = 10
            five = np.full((256, 256), 20.)
            five[:, 37] = np.nan
            for mode in ("DEM1A", "DEM5A"):
                with self.subTest(mode=mode):
                    urls = []
                    def download(client, url):
                        urls.append(url)
                        return png(one if "/dem1a_png/" in url else five)
                    out = root/mode
                    cmd = ["classify_ortho.py", str(image), "--features", "rgb,elevation,terrain", "--dem-source", mode,
                           "--terrain-windows", "15", "--clusters", "3", "--samples", "100", "--out", str(out)]
                    with patch("gsi_dem.TileClient._download", new=download), patch.object(sys, "argv", cmd):
                        classify_ortho.main()
                    info = json.loads((out/"run_info.json").read_text(encoding="utf-8"))
                    dem_info = json.loads((out/"dem_info.json").read_text(encoding="utf-8"))
                    self.assertEqual(info["dem_source"], mode)
                    self.assertEqual(dem_info["source"], mode)
                    self.assertEqual(info["feature_metadata"]["terrain"]["source"], mode)
                    self.assertGreater(info["valid_pixels"], 3)
                    with rasterio.open(out/"dem_source.tif") as src:
                        np.testing.assert_array_equal(src.read(1)[1, [0, 20, 24]], [1 if mode == "DEM1A" else 5, 0, 5])
                    with rasterio.open(out/"terrain_source.tif") as src:
                        codes = set(np.unique(src.read(1)))
                        self.assertIn(5, codes)
                        self.assertEqual(1 in codes, mode == "DEM1A")
                    if mode == "DEM5A":
                        self.assertTrue(all("/dem5a_png/15/" in url for url in urls))
                    else:
                        self.assertTrue(any("/dem1a_png/17/" in url for url in urls))
                        self.assertTrue(any("/dem5a_png/15/" in url for url in urls))


if __name__ == "__main__":
    unittest.main()
