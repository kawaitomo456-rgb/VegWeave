"""Reset scoping, bilingual UI persistence and stable processing parameters."""
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from gui_jobs import ACTIONS, FEATURES, defaults, build_arguments
from gui_i18n import EN


class LanguageResetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from gui_app import create_application
        cls.application = QApplication.instance() or create_application([])

    def window(self):
        from gui_app import MainWindow
        result = MainWindow()
        for action, form in result.forms.items():
            form.apply_values(defaults(action))
        result.change_language("ja")
        return result

    def test_all_metadata_has_english_translation(self):
        def check(text):
            if re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text):
                self.assertIn(text, EN)
                self.assertFalse(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", EN[text]))
        for action in ACTIONS.values():
            check(action["title"])
            check(action["subtitle"])
            for field in action["fields"]:
                check(field.label)
                check(field.tip)
                for _, text in field.options:
                    check(text)
        for _, text in FEATURES:
            check(text)

    def test_reset_every_task_preserves_other_tasks_language_and_files(self):
        window = self.window()
        with tempfile.TemporaryDirectory() as folder:
            sentinel = Path(folder)/"existing.tif"
            sentinel.write_bytes(b"Existing result must be preserved")
            for action, form in window.forms.items():
                changes = {}
                for field in ACTIONS[action]["fields"]:
                    changes[field.key] = (["rgb", "hsv"] if field.kind == "features" else
                        not field.default if field.kind == "bool" else field.options[-1][0] if field.kind == "choice" else
                        "99" if field.kind in ("float", "int") else str(sentinel))
                form.apply_values(changes)
            window.change_language("en")
            for action, form in window.forms.items():
                before = {key: item.values() for key, item in window.forms.items()}
                self.assertTrue(form.reset_defaults(confirm=False))
                self.assertEqual(form.values(), defaults(action))
                self.assertFalse(form.advanced_box.isChecked())
                self.assertEqual(window.i18n.code, "en")
                self.assertEqual(form.reset_button.text(), "Reset this task")
                for other, item in window.forms.items():
                    if other != action:
                        self.assertEqual(item.values(), before[other])
                self.assertEqual(sentinel.read_bytes(), b"Existing result must be preserved")
        window.close()

    def test_language_switch_preserves_values_args_and_persists(self):
        window = self.window()
        window.forms["cluster"].apply_values({"image": "写真 {日本語}.tif", "out": "分類結果", "features": ["rgb", "hsv"], "clusters": "12", "k_search_enabled": True})
        before = {key: form.values() for key, form in window.forms.items()}
        args = build_arguments("cluster", before["cluster"], validate_paths=False)
        window.change_language("en")
        self.assertEqual(window.run_button.text(), "Run")
        self.assertEqual(window.navigation.item(2).text(), "Train a model")
        self.assertIn("Ready.", window.status.text())
        for action, form in window.forms.items():
            self.assertEqual(form.values(), before[action])
        self.assertEqual(build_arguments("cluster", window.forms["cluster"].values(), validate_paths=False, language="en"), args)
        project = json.loads(json.dumps(window.project()))
        self.assertEqual(project["language"], "en")
        window.change_language("ja")
        self.assertEqual(window.run_button.text(), "実行する")
        self.assertIsNotNone(window.qt_translator)
        window.apply_project(project)
        self.assertEqual(window.i18n.code, "en")
        self.assertIsNone(window.qt_translator)
        window.close()
        from gui_app import MainWindow
        restored = MainWindow()
        self.assertEqual(restored.i18n.code, "en")
        self.assertEqual(restored.forms["cluster"].values(), before["cluster"])
        restored.close()

    def test_cancel_reset_and_english_validation_and_csv_editor(self):
        from PySide6.QtWidgets import QMessageBox
        from gui_app import ClassEditor
        window = self.window()
        form = window.forms["train"]
        form.apply_values({"trials": "31", "algorithm": "svm"})
        before = form.values()
        window.change_language("en")
        with patch("gui_app.QMessageBox.question", return_value=QMessageBox.StandardButton.No):
            self.assertFalse(form.reset_defaults())
        self.assertEqual(form.values(), before)
        with self.assertRaisesRegex(ValueError, "Specify"):
            build_arguments("train", defaults("train"), validate_paths=False, language="en")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"classes.csv"
            path.write_text("cluster_id,class_name,pixel_count\n1,樹林,10\n", encoding="utf-8-sig")
            editor = ClassEditor(path, window.forms["export"])
            self.assertEqual(editor.windowTitle(), "Edit class names")
            self.assertEqual(editor.table.horizontalHeaderItem(0).text(), "Class ID")
            self.assertEqual(editor.table.item(0, 2).text(), "樹林")
            editor.close()
        window.close()


if __name__ == "__main__":
    unittest.main()
