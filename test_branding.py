"""Product identity, isolated home overrides and non-destructive legacy restore."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vegetation_app import APP_NAME,application_home,settings_restore_path


class BrandingTests(unittest.TestCase):
    def environment(self,folder):
        return patch.dict(os.environ,{'LOCALAPPDATA':str(folder),'VEGWEAVE_HOME':'','VEGETATION_APP_HOME':''})

    def test_default_home_and_both_environment_overrides(self):
        with tempfile.TemporaryDirectory() as folder,self.environment(folder):
            root=Path(folder)
            self.assertEqual(APP_NAME,'VegWeave')
            self.assertEqual(application_home(),root/'VegWeave')
            with patch.dict(os.environ,{'VEGETATION_APP_HOME':str(root/'legacy_override')}):
                self.assertEqual(application_home(),root/'legacy_override')
                with patch.dict(os.environ,{'VEGWEAVE_HOME':str(root/'new_override')}):
                    self.assertEqual(application_home(),root/'new_override')

    def test_restore_prefers_new_settings_and_explicit_overrides_are_isolated(self):
        with tempfile.TemporaryDirectory() as folder,self.environment(folder):
            root=Path(folder);legacy=root/'VegetationMapper/settings.json'
            legacy.parent.mkdir();legacy.write_text('{}',encoding='utf8')
            self.assertEqual(settings_restore_path(),legacy)
            current=application_home()/'settings.json';current.write_text('{}',encoding='utf8')
            self.assertEqual(settings_restore_path(),current)
            with patch.dict(os.environ,{'VEGWEAVE_HOME':str(root/'test_override')}):
                self.assertEqual(settings_restore_path(),root/'test_override/settings.json')

    def test_gui_name_bilingual_legacy_project_restore_and_save_to_new_home(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from gui_app import MainWindow,create_application
        app=QApplication.instance() or create_application([])
        with tempfile.TemporaryDirectory() as folder,self.environment(folder):
            root=Path(folder);legacy=root/'VegetationMapper/settings.json';legacy.parent.mkdir()
            payload=dict(version='7.3',language='en',action='cluster',forms={'cluster':{'clusters':'12'}})
            original=json.dumps(payload).encode('utf8');legacy.write_bytes(original)
            window=MainWindow()
            self.assertEqual(app.applicationName(),'VegWeave')
            self.assertIn('VegWeave',window.windowTitle())
            self.assertEqual(window.forms['cluster'].values()['clusters'],'12')
            self.assertEqual(window.i18n.code,'en')
            window.change_language('ja')
            self.assertIn('VegWeave',window.windowTitle())
            self.assertNotIn('VegetationMapper',window.windowTitle())
            window.close()
            saved=json.loads((root/'VegWeave/settings.json').read_text('utf8'))
            self.assertEqual(saved['language'],'ja')
            self.assertEqual(legacy.read_bytes(),original)
            self.assertEqual(settings_restore_path(),root/'VegWeave/settings.json')


if __name__=='__main__':unittest.main()
