"""Numerical and integration checks for the v3 feature pipeline (offline)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

import classify_ortho
import feature_engine as fe
import gsi_dem
from test_dem import png


class FeatureTests(unittest.TestCase):
    def test_hue_wrap_greenness_and_undefined_vari(self):
        rgb = np.array([[[1, .01, 0], [1, 0, .01], [.4, .4, .4], [0, 1, 0], [.2, .2, .4]]], dtype=np.float32)
        arrays, names, _ = fe.image_features(rgb, np.ones((1, 5), bool), ["hsv", "vegetation"], [])
        values = dict(zip(names, arrays))
        self.assertGreater(values["hue_cos_s"][0, 0], .99)
        self.assertGreater(values["hue_cos_s"][0, 1], .99)
        self.assertLess(abs(values["hue_sin_s"][0, 0]-values["hue_sin_s"][0, 1]), .03)
        self.assertEqual(float(values["hue_cos_s"][0, 2]), 0)
        self.assertAlmostEqual(float(values["exg_normalized"][0, 3]), 2)
        self.assertAlmostEqual(float(values["vari"][0, 3]), 1)
        self.assertTrue(np.isnan(values["vari"][0, 4]))

    def test_flat_image_texture_edges_and_invalid_support(self):
        rgb = np.full((21, 21, 3), .4, dtype=np.float32)
        valid = np.ones((21, 21), bool)
        valid[10, 10] = False
        arrays, names, _ = fe.image_features(rgb, valid, ["texture", "edge"], [("3m", (3, 3))])
        values = dict(zip(names, arrays))
        for name in names:
            self.assertAlmostEqual(float(values[name][5, 5]), 0, places=5)
            self.assertTrue(np.isnan(values[name][10, 10]))
        self.assertTrue(np.isnan(values["gray_std_3m"][9, 9]))

    def test_terrain_plane_tpi_relief_and_bowl(self):
        rr, cc = np.mgrid[-30:31, -30:31]
        plane = 100+2*cc*5+3*rr*5
        arrays, names = fe.terrain_features(plane.astype(float), 5, [15], True)
        values = dict(zip(names, arrays))
        self.assertAlmostEqual(float(values["slope_deg"][30, 30]), np.degrees(np.arctan(np.sqrt(13))), places=4)
        self.assertAlmostEqual(float(values["tpi_15m"][30, 30]), 0, places=5)
        self.assertAlmostEqual(float(values["relief_15m"][30, 30]), 50, places=5)
        self.assertAlmostEqual(float(values["curvature_laplacian_per_m"][30, 30]), 0, places=5)
        bowl = .01*((cc*5)**2+(rr*5)**2)
        arrays, names = fe.terrain_features(bowl, 5, [15], True)
        self.assertAlmostEqual(float(dict(zip(names, arrays))["curvature_laplacian_per_m"][30, 30]), .04, places=5)
        _, default_names = fe.terrain_features(bowl, 5, [15], False)
        self.assertFalse(any("curvature" in name for name in default_names))
        plane = plane.astype(float)
        plane[30, 30] = np.nan
        arrays, _ = fe.terrain_features(plane, 5, [15], False)
        self.assertTrue(all(np.isnan(v[30, 30]) for v in arrays))

    def test_halo_features_do_not_depend_on_processing_block_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/"image.tif"
            rgb = np.random.default_rng(10).integers(5, 250, (3, 81, 79), dtype=np.uint8)
            with rasterio.open(image, "w", driver="GTiff", width=79, height=81, count=3,
                               crs="EPSG:32654", transform=from_origin(380000, 3950000, .2, .2), dtype="uint8") as dst:
                dst.write(rgb)
            outputs = []
            for block_size in (16, 64):
                out = root/f"block{block_size}"
                cmd = ["classify_ortho.py", str(image), "--features", "rgb,hsv,vegetation,texture,edge",
                       "--clusters", "3", "--samples", "100", "--block-size", str(block_size), "--out", str(out)]
                with patch.object(sys, "argv", cmd):
                    classify_ortho.main()
                with rasterio.open(out/"features.tif") as src:
                    outputs.append(src.read())
                    self.assertIn("gray_entropy_3m", src.descriptions)
            np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-5)

    def test_full_pipeline_separate_terrain_grid_and_buffer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/"image.tif"
            rgb = np.random.default_rng(20).integers(20, 220, (3, 80, 80), dtype=np.uint8)
            affine = from_origin(380000, 3950000, .5, .5)
            with rasterio.open(image, "w", driver="GTiff", width=80, height=80, count=3,
                               crs="EPSG:32654", transform=affine, dtype="uint8") as dst:
                dst.write(rgb)
            # Linear height field in Web Mercator tile pixel indices; enough to
            # exercise derivatives and retain real coordinate transformations.
            def download(client, url):
                self.assertIn("/dem5a_png/15/", url)
                zoom, x, y = map(int, url.split("/")[-3:-1]+[url.split("/")[-1].split(".")[0]])
                rr, cc = np.mgrid[:256, :256]
                h = 100+.001*(x*256+cc)+.002*(y*256+rr)
                return png(h)
            out = root/"full"
            groups = "rgb,hsv,vegetation,texture,edge,elevation,terrain,curvature"
            cmd = ["classify_ortho.py", str(image), "--features", groups, "--clusters", "3",
                   "--samples", "200", "--group-weights", "terrain=0.3,hsv=0.5", "--out", str(out)]
            with patch("gsi_dem.TileClient._download", new=download), patch.object(sys, "argv", cmd):
                classify_ortho.main()
            with rasterio.open(out/"clusters.tif") as src:
                self.assertEqual(src.transform, affine)
                self.assertGreater(int((src.read(1)>0).sum()), 100)
            with rasterio.open(out/"terrain_dem.tif") as src:
                self.assertEqual(src.res, (5, 5))
                self.assertLess(src.bounds.left, 380000)
                self.assertGreater(src.bounds.top, 3950000)
            info = json.loads((out/"run_info.json").read_text(encoding="utf-8"))
            self.assertTrue(all("/dem5a_png/15/" in entry["url"] for entry in info["feature_metadata"]["terrain"]["tiles"]))
            self.assertEqual(len(info["feature_names"]), 23)
            self.assertIn("curvature_laplacian_per_m", info["feature_names"])
            a, b = [info["feature_names"].index(v) for v in ("hue_cos_s", "hue_sin_s")]
            self.assertEqual(info["scaler_scale"][a], info["scaler_scale"][b])
            self.assertGreaterEqual(info["scaler_scale"][a], .25)
            self.assertEqual(info["clip_low"][a], -1)
            self.assertEqual(info["clip_high"][b], 1)
            for group in set(info["feature_groups"]):
                indices = [i for i, g in enumerate(info["feature_groups"]) if g == group]
                norm = sum(info["feature_weights"][i]**2 for i in indices)**.5
                self.assertAlmostEqual(norm, info["weights"][group])
            with rasterio.open(out/"features.tif") as src:
                self.assertEqual(len(src.descriptions), 23)
                self.assertTrue(np.isfinite(src.read(masked=True).compressed()).all())

    def test_geographic_input_uses_metres_for_image_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/"geographic.tif"
            affine = from_origin(139.76, 35.68, .00001, .00001)
            rgb = np.random.default_rng(99).integers(20, 220, (3, 64, 64), dtype=np.uint8)
            with rasterio.open(image, "w", driver="GTiff", width=64, height=64, count=3,
                               crs="EPSG:4326", transform=affine, dtype="uint8") as dst:
                dst.write(rgb)
            out = root/"result"
            with patch.object(sys, "argv", ["classify_ortho.py", str(image), "--clusters", "3", "--out", str(out)]):
                classify_ortho.main()
            info = json.loads((out/"run_info.json").read_text(encoding="utf-8"))
            dx, dy = info["feature_metadata"]["image_pixel_m_at_aoi_centre"]
            self.assertTrue(.8 < dx < 1.0)
            self.assertTrue(1.0 < dy < 1.2)
            self.assertEqual(len(info["feature_names"]), 12)
            self.assertNotIn("hue_cos_s", info["feature_names"])
            self.assertNotIn("curvature_laplacian_per_m", info["feature_names"])
            with rasterio.open(out/"features.tif") as src:
                self.assertEqual(src.crs.to_epsg(), 4326)
                self.assertEqual(src.transform, affine)


if __name__ == "__main__":
    unittest.main()
