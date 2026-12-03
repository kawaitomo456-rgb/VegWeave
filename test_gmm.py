"""GMM fitting, shared outputs, count selection and unchanged k-means defaults."""
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from sklearn.metrics import adjusted_rand_score, silhouette_score

import classify_ortho
from cluster_models import fit_clusterer, model_centers
from k_search import evaluate_k
from test_dsm import fixture


class GMMTests(unittest.TestCase):
    def test_diagonal_and_full_recover_separated_distributions(self):
        rng = np.random.default_rng(4)
        x = np.vstack([rng.multivariate_normal([c, c], [[1, .85], [.85, 1]], 150) for c in (-6, 6)])
        for covariance in ("diag", "full"):
            model = fit_clusterer(x, 2, algorithm="gmm", gmm_covariance=covariance)
            probabilities = model.predict_proba(x)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12)
            self.assertGreater(adjusted_rand_score(np.repeat([0, 1], 150), model.predict(x)), .98)
            self.assertEqual(model_centers(model).shape, (2, 2))
        with self.assertRaisesRegex(ValueError, "did not converge"):
            fit_clusterer(rng.normal(size=(200, 4)), 4, algorithm="gmm", gmm_n_init=1, gmm_max_iter=1)

    def test_gmm_count_scores_match_estimators_and_common_pca(self):
        rng = np.random.default_rng(5)
        x = np.vstack([rng.normal(c, .2, (60, 3)) for c in (-6, 0, 6)])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models, info = evaluate_k(x, 1, 4, root, algorithm="gmm", repeats=2,
                gmm_n_init=1, silhouette_samples=500, plot_samples=100)
            self.assertEqual(info["algorithm"], "gmm")
            self.assertEqual(info["suggested_k_by_bic"], 3)
            with (root/"k_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                scores = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(scores[2]["bic_best"]), models[3].bic(x))
            self.assertAlmostEqual(float(scores[2]["aic_best"]), models[3].aic(x))
            self.assertAlmostEqual(float(scores[2]["silhouette_representative"]), silhouette_score(x, models[3].predict(x)))
            self.assertEqual(scores[0]["silhouette_mean"], "")
            self.assertEqual(scores[2]["inertia_mean"], "")
            with np.load(root/"pca_projection.npz") as p:
                expected = (models[3].means_-p["mean"])@p["components"].T
            with (root/"pca_centers.csv").open(encoding="utf-8-sig", newline="") as stream:
                centers = [r for r in csv.DictReader(stream) if r["k"] == "3"]
            np.testing.assert_allclose([[float(r["PC1"]),float(r["PC2"])] for r in centers], expected)
            self.assertTrue((root/"gmm_information_criteria.png").is_file())
            self.assertTrue((root/"silhouette_scores.png").is_file())
            self.assertFalse((root/"elbow.png").exists())
            self.assertEqual(list(root.glob("silhouette_k_*")), [])

    def test_pipeline_dsm_mask_probability_sieve_export_and_feature_replay(self):
        from export_classes import export_classes
        from supervised_core import recipe_from_config
        from supervised_io import generate_features
        from rasterio.windows import Window
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, dsm = fixture(root)
            with rasterio.open(dsm, "r+") as dst:
                z = dst.read(1)
                z[8:16,8:16] = -32767
                dst.write(z,1)
            out = root/"gmm"
            argv = ["cluster", str(image), "--algorithm", "gmm", "--features", "rgb,dsm", "--dsm", str(dsm),
                "--gmm-probability", "--clusters", "2", "--samples", "300", "--sieve-area-m2", "3",
                "--k-search", "1", "3", "--k-repeats", "1", "--gmm-n-init", "1", "--out", str(out)]
            with patch.object(sys, "argv", argv):
                classify_ortho.main()
            config = json.loads((out/"run_info.json").read_text(encoding="utf-8"))
            self.assertTrue(config["clustering_model"]["converged"])
            self.assertEqual(config["k_search_result"]["applied_k"], 2)
            self.assertTrue((out/"clusters_sieved.tif").is_file())
            with rasterio.open(out/"clusters.tif") as labels, rasterio.open(out/"cluster_probability.tif") as probabilities:
                a, p = labels.read(1), probabilities.read(1,masked=True)
                np.testing.assert_array_equal(a==0,np.ma.getmaskarray(p))
                self.assertEqual(int(a[22,22]),0)
                self.assertTrue(((p.compressed()>=.5)&(p.compressed()<=1)).all())
                self.assertEqual(labels.transform, probabilities.transform)
            names = root/"names.csv"
            names.write_text("cluster_id,class_name\n1,樹林\n2,草地\n",encoding="utf-8-sig")
            export_classes(out/"clusters_sieved.tif", names, root/"export", vector_format="gpkg")
            self.assertTrue((root/"export/classified.gpkg").is_file())
            replay = root/"replay"
            replay.mkdir()
            generated, _ = generate_features(image,recipe_from_config(config),replay,dsm=dsm)
            with rasterio.open(out/"features.tif") as first,rasterio.open(generated) as second:
                np.testing.assert_array_equal(first.read(),second.read())

    def test_default_kmeans_matches_explicit_and_no_probability_by_default(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,_=fixture(root)
            for name,extra in (("default",[]),("explicit",["--algorithm","kmeans"]),("gmm",["--algorithm","gmm"])):
                argv=["cluster",str(image),"--features","rgb","--clusters","2","--samples","200","--out",str(root/name),*extra]
                with patch.object(sys,"argv",argv):
                    classify_ortho.main()
                self.assertFalse((root/name/"cluster_probability.tif").exists())
            with rasterio.open(root/"default/clusters.tif") as a,rasterio.open(root/"explicit/clusters.tif") as b:
                np.testing.assert_array_equal(a.read(),b.read())

    def test_gui_default_conditional_fields_and_legacy_settings(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        from gui_app import TaskForm
        from gui_jobs import build_arguments,defaults
        app=QApplication.instance() or QApplication([])
        form=TaskForm("cluster")
        form.advanced_box.setChecked(True)
        self.assertEqual(form.values()["algorithm"],"kmeans")
        self.assertFalse(form.rows["gmm_covariance"].isEnabled())
        form.apply_values(dict(algorithm="gmm",gmm_probability=True,gmm_covariance="full",image="image.tif",out="output"))
        self.assertTrue(form.rows["gmm_covariance"].isEnabled())
        args=build_arguments("cluster",form.values(),validate_paths=False)
        self.assertIn("--gmm-probability",args)
        self.assertEqual(args[args.index("--gmm-covariance")+1],"full")
        form.reset_defaults(confirm=False)
        self.assertEqual(form.values()["algorithm"],"kmeans")
        values=defaults("cluster")
        del values["algorithm"]
        values.update(image="old.tif",out="new",gmm_probability=True)
        args=build_arguments("cluster",values,validate_paths=False)
        self.assertEqual(args[args.index("--algorithm")+1],"kmeans")
        self.assertNotIn("--gmm-probability",args)
        form.close()
        from gui_app import MainWindow
        window=MainWindow()
        window.forms["cluster"].apply_values(dict(algorithm="gmm"))
        window.apply_project({"forms":{"cluster":{"clusters":"9"}}})
        self.assertEqual(window.forms["cluster"].values()["algorithm"],"kmeans")
        window.close()


if __name__ == "__main__":
    unittest.main()
