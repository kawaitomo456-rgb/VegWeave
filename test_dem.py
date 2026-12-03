"""Offline regression checks: DEM5A-only access, HTTP failures and full pipeline."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

import classify_ortho
import gsi_dem


def png(heights):
    values = np.where(np.isfinite(heights), np.rint(np.nan_to_num(heights) * 100), 8388608).astype(np.int64)
    values %= 16777216
    rgb = np.stack(((values >> 16) & 255, (values >> 8) & 255, values & 255), axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def coordinates(x, y, cols, rows, zoom=17):
    size = (1 << zoom) * 256
    mx = (x * 256 + np.array(cols) + .5) / size * (2*gsi_dem.HALF_WORLD) - gsi_dem.HALF_WORLD
    my = gsi_dem.HALF_WORLD - (y * 256 + np.array(rows) + .5) / size * (2*gsi_dem.HALF_WORLD)
    return mx, my


class Tests(unittest.TestCase):
    def test_decode_signed_nodata(self):
        h = np.full((256, 256), 100.25)
        h[0, :4] = [0, -12.34, np.nan, 4321.12]
        np.testing.assert_allclose(gsi_dem.decode_png(png(h)), h, atol=.001)

    def test_dem5a_only_and_native_zoom(self):
        five = np.full((256, 256), 20.)
        five[0, 2] = np.nan
        class Fake:
            def get(self, layer, z, x, y):
                assert layer == "dem5a_png"
                assert z == 15
                return five
        client = Fake()
        mx, my = coordinates(116000, 51000, [0, 4, 8], [0, 0, 0])
        heights, source = gsi_dem.sample_dem5a(client, mx, my)
        np.testing.assert_allclose(heights, [20, 20, np.nan], equal_nan=True)
        np.testing.assert_array_equal(source, [5, 5, 0])

    def test_http_error_is_not_missing_dem(self):
        with tempfile.TemporaryDirectory() as folder:
            client = gsi_dem.TileClient(folder)
            with patch("gsi_dem.urlopen", side_effect=HTTPError("url", 404, "absent", {}, None)):
                self.assertIsNone(client._download("https://example.invalid/tile"))
            with patch("gsi_dem.urlopen", side_effect=URLError("offline")), patch("gsi_dem.time.sleep"):
                with self.assertRaisesRegex(RuntimeError, "not treated as missing"):
                    client._download("https://example.invalid/tile")
            with patch("gsi_dem.urlopen", side_effect=HTTPError("url", 403, "forbidden", {}, None)):
                with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
                    client._download("https://example.invalid/tile")

    def test_other_dem_sources_are_rejected_without_network(self):
        with tempfile.TemporaryDirectory() as folder:
            client = gsi_dem.TileClient(folder)
            with patch.object(client, "_download") as download:
                with self.assertRaisesRegex(ValueError, "only DEM5A"):
                    client.get("dem1a_png", 17, 116423, 51613)
                with self.assertRaisesRegex(ValueError, "only DEM5A"):
                    client.get("dem5a_png", 14, 1, 1)
                download.assert_not_called()

    def test_pipeline_mask_alignment_and_rgb_regression(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "ortho.tif"
            mx, my = coordinates(116000, 51000, [0], [0])
            res = 2*gsi_dem.HALF_WORLD / ((1 << 17)*256)
            affine = from_origin(mx[0]-res/2, my[0]+res/2, res, res)
            rgb = np.random.default_rng(5).integers(1, 255, (3, 32, 32), dtype=np.uint8)
            rgb[:, 0, 0] = 0
            with rasterio.open(image, "w", driver="GTiff", width=32, height=32, count=3,
                               dtype="uint8", crs="EPSG:3857", transform=affine, nodata=0) as dst:
                dst.write(rgb)
            five = np.full((256, 256), 20.)
            five[:, 2] = np.nan
            calls = []
            def download(client, url):
                self.assertIn("/dem5a_png/15/", url)
                calls.append(url)
                return png(five)
            out = root / "classified"
            cmd = ["classify_ortho.py", str(image), "--with-dem", "--features", "rgb,elevation", "--clusters", "3",
                   "--samples", "100", "--out", str(out)]
            with patch("gsi_dem.TileClient._download", new=download), patch.object(sys, "argv", cmd):
                classify_ortho.main()
            with rasterio.open(out / "dem.tif") as dem, rasterio.open(out / "dem_source.tif") as source, \
                 rasterio.open(out / "clusters.tif") as clusters:
                self.assertEqual(dem.transform, affine)
                np.testing.assert_array_equal(source.read(1)[1, [0, 4, 8]], [5, 5, 0])
                values = clusters.read(1)
                self.assertEqual(int(values[0, 0]), 0)
                self.assertTrue((values[:, 8:12] == 0).all())
                self.assertTrue((values[1:, :4] > 0).all())
            info = json.loads((out / "dem_info.json").read_text(encoding="utf-8"))
            self.assertTrue(info["complete"])
            self.assertGreater(info["counts"]["DEM5A"], 0)
            self.assertEqual(sum(info["counts"].values()), 1024)
            self.assertEqual(len(calls), 1)
            self.assertTrue(all("/dem5a_png/15/" in entry["url"] for entry in info["tiles"]))
            # Reuse cache without any network access; subset is georeferenced correctly.
            subset = root / "subset"
            x0, y0 = affine * (4, 4)
            x1, y1 = affine * (16, 16)
            from rasterio.warp import transform
            lon, lat = transform("EPSG:3857", "EPSG:4326", [x0, x1], [y0, y1])
            aoi = root / "area.geojson"
            aoi.write_text(json.dumps({"type": "Polygon", "coordinates": [[[lon[0], lat[0]],
                [lon[1], lat[0]], [lon[1], lat[1]], [lon[0], lat[1]], [lon[0], lat[0]]]]}), encoding="utf-8")
            subset_args = ["classify_ortho.py", str(image), "--dem-only", "--aoi", str(aoi), "--out", str(subset)]
            with patch("gsi_dem.TileClient._download", side_effect=AssertionError("cache was not reused")), \
                 patch.object(sys, "argv", subset_args):
                classify_ortho.main()
            with rasterio.open(subset / "dem_source.tif") as subset_source:
                self.assertLess(subset_source.width, 32)
                self.assertLess(subset_source.height, 32)
                self.assertGreater(int((subset_source.read(1) > 0).sum()), 0)
            rgb_out = root / "rgb_only"
            with patch.object(sys, "argv", ["classify_ortho.py", str(image), "--features", "rgb", "--clusters", "3", "--samples", "100", "--out", str(rgb_out)]):
                classify_ortho.main()
            with rasterio.open(rgb_out / "clusters.tif") as clusters:
                self.assertEqual(int((clusters.read(1) > 0).sum()), 1023)


if __name__ == "__main__":
    unittest.main()
