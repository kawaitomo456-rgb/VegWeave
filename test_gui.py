"""Validate form-to-command mapping without starting expensive image jobs."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from gui_jobs import ACTIONS, build_arguments, defaults


class GUIJobTests(unittest.TestCase):
    def values(self, action):
        values = defaults(action)
        for field in ACTIONS[action]["fields"]:
            if field.required:
                values[field.key] = f"example_{field.key}"
        return values

    def test_cluster_mapping_and_disabled_k_search(self):
        import classify_ortho
        values = self.values("cluster")
        values.update(features=["rgb"], clusters="3", region="whole", aoi="does_not_exist")
        args = build_arguments("cluster", values, validate_paths=False)
        self.assertNotIn("--aoi", args)
        self.assertNotIn("--k-search", args)
        with patch.object(sys, "argv", ["cluster", *args]):
            parsed = classify_ortho.arguments()
        self.assertEqual(parsed.clusters, 3)
        self.assertEqual(parsed.features, ["rgb"])
        values.update(k_search_enabled=True, k_min="1", k_max="20", k_search_only=True)
        args = build_arguments("cluster", values, validate_paths=False)
        self.assertEqual(args[args.index("--k-search")+1:args.index("--k-search")+3], ["1", "20"])
        self.assertIn("--k-search-only", args)

    def test_eval_fraction_and_full_image_override(self):
        values = self.values("train")
        args = build_arguments("train", values, validate_paths=False)
        self.assertEqual(args[args.index("--test-fraction")+1], "0.2")
        self.assertNotIn("--samples-per-class", args)
        self.assertNotIn("--buffer-m", args)
        values["test_percent"] = "90"
        with self.assertRaises(ValueError):
            build_arguments("train", values, validate_paths=False)
        values = self.values("features")
        values["region"] = "whole"
        self.assertIn("--whole-image", build_arguments("features", values, validate_paths=False))

    def test_invalid_input_and_existing_output(self):
        values = self.values("cluster")
        values.update(region="bbox", bbox="1 2 3")
        with self.assertRaises(ValueError):
            build_arguments("cluster", values, validate_paths=False)
        values.update(region="whole", features=[])
        with self.assertRaises(ValueError):
            build_arguments("cluster", values, validate_paths=False)
        with tempfile.TemporaryDirectory() as folder:
            values = self.values("sieve")
            image = Path(folder)/"labels.tif"
            image.touch()
            values.update(classification=str(image), out=folder)
            with self.assertRaisesRegex(ValueError, "新しい名前"):
                build_arguments("sieve", values)

    def test_qt_forms_and_settings_roundtrip(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from gui_app import MainWindow, ClassEditor
        application = QApplication.instance() or QApplication([])
        window = MainWindow()
        self.assertEqual(len(window.forms), 10)
        self.assertNotIn("plots", window.forms)
        legacy = {"action": "plots", "forms": {"plots": {"run_dir": "old_training"}, "cluster": {"clusters": "9"}}}
        window.apply_project(legacy)
        self.assertEqual(window.forms["cluster"].values()["clusters"], "9")
        self.assertNotIn("plots", window.project()["forms"])
        self.assertGreaterEqual(window.navigation.sizeHintForRow(0), 44)
        values = window.project()
        values["forms"]["train"]["algorithm"] = "lightgbm"
        values["forms"]["cluster"]["features"] = ["rgb", "hsv"]
        window.apply_project(json.loads(json.dumps(values)))
        self.assertEqual(window.project()["forms"]["train"]["algorithm"], "lightgbm")
        self.assertEqual(window.project()["forms"]["cluster"]["features"], ["rgb", "hsv"])
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder)/"names.csv"
            csv_path.write_text("cluster_id,class_name,pixel_count\n1,樹林,5\n", encoding="cp932")
            editor = ClassEditor(csv_path, window)
            self.assertEqual(editor.table.item(0, 2).text(), "樹林")
            edited = Path(folder)/"edited.csv"
            editor.table.item(0, 2).setText("草地")
            with patch("gui_app.QFileDialog.getSaveFileName", return_value=(str(edited), "CSV (*.csv)")):
                editor.save()
            self.assertIn("草地", edited.read_text(encoding="utf-8-sig"))
            self.assertIn("樹林", csv_path.read_text(encoding="cp932"))
            editor.close()
        window.close()

    def test_edit_csv_chooser_and_export_handoff(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QDialog
        from gui_app import TaskForm
        application = QApplication.instance() or QApplication([])
        form = TaskForm("export")
        form.show()
        application.processEvents()
        self.assertTrue(form.edit_csv_button.isVisible())
        self.assertFalse(form.scroll.isAncestorOf(form.edit_csv_button))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"class_labels.csv"
            source.write_text("cluster_id,class_name,pixel_count\n1,樹林,5\n", encoding="utf-8-sig")
            edited = Path(folder)/"named.csv"
            with patch("gui_app.QFileDialog.getOpenFileName", return_value=(str(source), "")), patch("gui_app.ClassEditor") as editor:
                editor.return_value.exec.return_value = QDialog.DialogCode.Accepted
                editor.return_value.saved_path = edited
                form.edit_csv()
            self.assertEqual(form.controls["labels"].text(), str(edited))
            editor.assert_called_once_with(source, form, name_column="class_name")
            form.controls["labels"].clear()
            with patch("gui_app.QFileDialog.getOpenFileName", return_value=("", "")), patch("gui_app.ClassEditor") as editor:
                form.edit_csv()
                editor.assert_not_called()
            self.assertEqual(form.controls["labels"].text(), "")
        form.close()

    def test_editor_preserves_ids_extra_columns_and_custom_name_column(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import csv
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        from gui_app import ClassEditor
        application = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"classes.csv"
            original = "cluster_id,label,pixel_count,mean_red\n7,樹林,125,0.231\n9,草地,87,0.452\n"
            source.write_text(original, encoding="utf-8-sig")
            editor = ClassEditor(source, name_column="label")
            self.assertFalse(editor.table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable)
            editor.table.item(0, 2).setText("草地")
            target = Path(folder)/"named.csv"
            with patch("gui_app.QFileDialog.getSaveFileName", return_value=(str(target), "")):
                editor.save()
            with target.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows, [dict(cluster_id="7", label="草地", pixel_count="125", mean_red="0.231"),
                                    dict(cluster_id="9", label="草地", pixel_count="87", mean_red="0.452")])
            self.assertEqual(source.read_text(encoding="utf-8-sig"), original)
            editor.close()


if __name__ == "__main__":
    unittest.main()
