"""Known clusters, shared PCA, undefined cases and CLI integration."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from sklearn.metrics import silhouette_score, silhouette_samples

import classify_ortho
from k_search import evaluate_k


class KSearchTests(unittest.TestCase):
    def test_known_three_groups_and_original_space_metrics(self):
        rng = np.random.default_rng(5)
        X = np.vstack([rng.normal(loc=center, scale=.12, size=(45, 5)) for center in (-5, 0, 5)])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models, info = evaluate_k(X, 1, 4, root, repeats=1, silhouette_samples=500, plot_samples=80)
            self.assertEqual(info["suggested_k_by_silhouette"], 3)
            with (root/"k_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                scores = list(csv.DictReader(stream))
            self.assertEqual(scores[0]["silhouette_mean"], "")
            self.assertIn("undefined", scores[0]["status"])
            labels = models[3].predict(X)
            self.assertAlmostEqual(float(scores[2]["silhouette_mean"]), silhouette_score(X, labels), places=10)
            exact_inertia = ((X-models[3].cluster_centers_[labels])**2).sum()
            self.assertAlmostEqual(float(scores[2]["inertia_best"]), exact_inertia, places=8)
            with np.load(root/"pca_projection.npz") as stored:
                projection = {key: stored[key].copy() for key in stored.files}
            with (root/"pca_centers.csv").open(encoding="utf-8-sig", newline="") as stream:
                centers = [row for row in csv.DictReader(stream) if row["k"] == "3"]
            actual = np.array([[float(row["PC1"]), float(row["PC2"])] for row in centers])
            expected = (models[3].cluster_centers_-projection["mean"]) @ projection["components"].T
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            from PIL import Image
            self.assertFalse((root/"k_evaluation.png").exists())
            self.assertEqual(list(root.glob("silhouette_k_*")), [])
            self.assertFalse(any(name.startswith("silhouette_k_") for name in info["files"]))
            for filename in ("elbow.png", "silhouette_scores.png", "pca_k_001.png", "pca_k_003.png"):
                with Image.open(root/filename) as graph:
                    graph.load()
                    self.assertGreater(graph.width, 500)

    def test_representative_distribution_matches_returned_model(self):
        rng = np.random.default_rng(31)
        X = rng.normal(size=(80, 4))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models, info = evaluate_k(X, 3, 3, root, repeats=3, silhouette_samples=60)
            with np.load(root/"pca_projection.npz") as stored:
                indices = stored["silhouette_sample_indices"].copy()
            expected_labels = models[3].predict(X[indices])
            expected = silhouette_samples(X[indices], expected_labels)
            with (root/"silhouette_samples.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["sample_index"]) for row in rows], list(indices))
            np.testing.assert_array_equal([int(row["cluster_id"]) for row in rows], expected_labels+1)
            np.testing.assert_allclose([float(row["silhouette"]) for row in rows], expected, atol=1e-12)
            with (root/"k_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertAlmostEqual(float(row["silhouette_representative"]), expected.mean(), places=12)
            self.assertEqual(list(root.glob("silhouette_k_*")), [])

    def test_too_few_distinct_vectors_and_undefined_silhouette(self):
        X = np.array([[0., 0.]]*10 + [[4., 4.]]*10)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models, info = evaluate_k(X, 1, 3, root, repeats=1)
            self.assertEqual(set(models), {1, 2})
            self.assertEqual(info["suggested_k_by_silhouette"], 2)
            with (root/"k_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn("skipped", rows[2]["status"])
            self.assertEqual(rows[2]["inertia_mean"], "")

    def test_cli_search_only_and_selected_cluster_raster(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/"image.tif"
            rng = np.random.default_rng(4)
            rgb = rng.integers(20, 230, (3, 24, 24), dtype=np.uint8)
            with rasterio.open(image, "w", driver="GTiff", width=24, height=24, count=3, dtype="uint8",
                               crs="EPSG:32654", transform=from_origin(380000, 3950000, 1, 1), nodata=0) as dst:
                dst.write(rgb)
            for only in (True, False):
                out = root/str(only)
                argv = ["classify_ortho.py", str(image), "--features", "rgb", "--clusters", "2",
                        "--samples", "80", "--k-search", "1", "3", "--k-repeats", "1",
                        "--silhouette-samples", "50", "--k-plot-samples", "30", "--out", str(out)]
                if only:
                    argv.append("--k-search-only")
                with patch.object(sys, "argv", argv):
                    classify_ortho.main()
                config = json.loads((out/"run_info.json").read_text(encoding="utf-8"))
                self.assertTrue((out/"features.tif").exists())
                self.assertEqual((out/"clusters.tif").exists(), not only)
                self.assertEqual(config["k_search_result"]["applied_k"], None if only else 2)
                self.assertTrue(config["k_search_result"]["complete"])
                if not only:
                    with rasterio.open(out/"clusters.tif") as src:
                        self.assertEqual(set(np.unique(src.read(1))), {1, 2})

    def test_one_feature_projection_pads_second_axis(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models, info = evaluate_k(np.array([[-4.], [-3.9], [-4.1], [4.], [3.9], [4.1]]),
                                      1, 2, root, repeats=1)
            self.assertEqual(info["suggested_k_by_silhouette"], 2)
            with (root/"pca_samples.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertTrue(all(float(row["PC2"]) == 0 for row in csv.DictReader(stream)))


if __name__ == "__main__":
    unittest.main()
