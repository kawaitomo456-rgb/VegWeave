"""Public parcel attributes, clipping/CRS, manual decisions, provenance and UI jobs."""
import hashlib
import ast
import json
import os
import re
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely.geometry import box,mapping,shape

from test_paddy import fixture
from paddy_common import read_parcels,save_review
from paddy_merge import merge_paddy
from public_gis import category_key,suggested_class,inspect_public_gis,import_public_gis,ImportCancelled


def public_fixture(root,extension="gpkg"):
    image,base,classes,_,data=fixture(root)
    source=root/f"public.{extension}"
    driver={"gpkg":"GPKG","geojson":"GeoJSON","shp":"ESRI Shapefile","fgb":"FlatGeobuf"}[extension]
    schema=dict(geometry="Polygon",properties={"land_type":"int","polygon_uuid":"str","issue_year":"int"})
    # SHP deliberately uses a shorter ID field in its own test; modern formats preserve UUID.
    options=dict(driver=driver,schema=schema,crs="EPSG:4326",encoding="UTF-8")
    if extension=="gpkg":
        options["layer"]="fields"
    geometries=[box(380010,3949940,380050,3949990),box(380090,3949940,380140,3949990),
        box(379980,3949990,380020,3950020),box(390000,3940000,390050,3940050)]
    with fiona.open(source,"w",**options) as dst:
        for index,(geometry,code) in enumerate(zip(geometries,(100,200,900,100))):
            dst.write(dict(geometry=transform_geom("EPSG:32654","EPSG:4326",mapping(geometry)),
                properties=dict(land_type=code,polygon_uuid=f"public-{index}",issue_year=2026)))
    return image,base,classes,source,data


class PublicGISTests(unittest.TestCase):
    def test_import_review_ui_has_english_translations(self):
        from gui_i18n import EN
        for name in ("public_gis_dialog.py","paddy_review.py"):
            tree=ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node,ast.Call) and node.args and isinstance(node.args[0],ast.Constant)
                        and isinstance(node.args[0].value,str)
                        and (isinstance(node.func,ast.Attribute) and node.func.attr=="t" or isinstance(node.func,ast.Name) and node.func.id=="t")):
                    value=node.args[0].value
                    if re.search(r"[\u3040-\u30ff\u3400-\u9fff]",value):
                        self.assertIn(value,EN)

    def test_attribute_codes_and_sampling_in_map_extent(self):
        self.assertEqual([category_key(v) for v in (100,100.0,"100.0"," 田 ",None)],["100","100","100","田",""])
        self.assertEqual([suggested_class(v) for v in (100,"200","田","畑",900)],["水田","畑","水田","畑",""])
        with tempfile.TemporaryDirectory() as folder:
            _,base,_,source,_=public_fixture(Path(folder))
            info=inspect_public_gis(source,classification=base)
            self.assertEqual(info["preferred"],"land_type")
            self.assertEqual(info["sampled"],3)
            self.assertEqual(info["values"]["land_type"],["100","200","900"])
            self.assertEqual(info["layers"],["fields"])

    def test_formats_crs_clipping_manual_adoption_and_source_provenance(self):
        for extension in ("gpkg","geojson","fgb","shp"):
            with self.subTest(extension=extension),tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                image,base,classes,source,data=public_fixture(root,extension)
                digest=hashlib.sha256(base.read_bytes()).hexdigest()
                source_digest=hashlib.sha256(source.read_bytes()).hexdigest()
                out=root/"imported"
                info=import_public_gis(source,base,classes,out,class_field="land_type",
                    class_mapping={"100":"水田","200":"畑"},image=image,source_name="Test parcel data",source_year="2026",source_url="https://example.test/data")
                self.assertEqual(info["count"],3)
                self.assertEqual(info["suggested"],2)
                self.assertEqual(info["public_gis"]["unmapped_values"],{"900":1})
                self.assertEqual(info["public_gis"]["clipped_parcels"],1)
                self.assertEqual(info["background_kind"],"orthophoto")
                rows,crs,schema=read_parcels(out/"paddy_candidates.gpkg")
                self.assertEqual({r["properties"]["review"] for r in rows},{0})
                for row in rows:
                    self.assertIsNone(row["properties"]["score"])
                    self.assertIsNone(row["properties"]["green_frac"])
                    attrs=json.loads(row["properties"]["source_attr"])
                    self.assertEqual(attrs["issue_year"],2026)
                    code=attrs["land_type"]
                    self.assertEqual(row["properties"]["source_type"],f"land_type={code}")
                    if code in (100,200):
                        row["properties"]["review"]=1
                    else:
                        self.assertEqual(row["properties"]["target_class"],"")
                        self.assertAlmostEqual(row["properties"]["area_m2"],200,places=3)
                reviewed=root/"reviewed.gpkg"
                save_review(out/"paddy_candidates.gpkg",reviewed,rows,crs,schema)
                report=merge_paddy(base,classes,reviewed,root/"merged")
                expected=data.copy()
                with rasterio.open(base) as src:
                    for row in rows:
                        if row["properties"]["review"]==1:
                            mask=rasterize([(row["geometry"],1)],out_shape=data.shape,transform=src.transform).astype(bool)&(data!=0)
                            expected[mask]=report["applied_classes"][row["properties"]["target_class"]]
                with rasterio.open(root/"merged/vegetation_with_paddy.tif") as src:
                    np.testing.assert_array_equal(src.read(1),expected)
                self.assertEqual(report["public_gis"]["source_year"],"2026")
                attribution=(root/"merged/SOURCE_DATA.txt").read_text(encoding="utf-8")
                self.assertIn("Test parcel data",attribution)
                self.assertIn("https://example.test/data",attribution)
                self.assertEqual(digest,hashlib.sha256(base.read_bytes()).hexdigest())
                self.assertEqual(source_digest,hashlib.sha256(source.read_bytes()).hexdigest())

    def test_empty_mappings_no_adoption_limit_cancel_and_missing_field(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            _,base,classes,source,_=public_fixture(root)
            out=root/"unassigned"
            info=import_public_gis(source,base,classes,out)
            self.assertEqual(info["background_kind"],"classification")
            self.assertEqual(info["suggested"],0)
            self.assertEqual({r["properties"]["target_class"] for r in read_parcels(out/"paddy_candidates.gpkg")[0]},{""})
            with self.assertRaisesRegex(ValueError,"No adopted"):
                merge_paddy(base,classes,out/"paddy_candidates.gpkg",root/"merged")
            for key,kwargs,error in (("limit",dict(max_parcels=1),"public parcels overlap"),
                    ("field",dict(class_field="missing"),"Category field not found")):
                with self.assertRaisesRegex(ValueError,error):
                    import_public_gis(source,base,classes,root/key,**kwargs)
                self.assertFalse((root/key).exists())
            with self.assertRaises(ImportCancelled):
                import_public_gis(source,base,classes,root/"cancelled",cancelled=lambda:True)
            self.assertFalse((root/"cancelled").exists())
            # Cancellation after preview generation must also leave no partial output.
            with patch("public_gis.create_preview",side_effect=ImportCancelled("cancel")):
                with self.assertRaises(ImportCancelled):
                    import_public_gis(source,base,classes,root/"late_cancel")
            self.assertFalse((root/"late_cancel").exists())
            self.assertFalse(list(root.glob(".public_gis_*")))

    def test_gui_async_mapping_preparation_and_preserve_classes_batch_adoption(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication,QMessageBox
        from PySide6.QtTest import QTest
        from gui_app import create_application,MainWindow
        from public_gis_dialog import PublicGISDialog
        from paddy_review import PaddyReview
        app=QApplication.instance() or create_application([])
        def wait(dialog):
            deadline=time.monotonic()+20
            while dialog.job is not None and time.monotonic()<deadline:
                app.processEvents();QTest.qWait(10)
            self.assertIsNone(dialog.job)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,classes,source,_=public_fixture(root)
            window=MainWindow();window.change_language("en")
            dialog=PublicGISDialog(str(base),str(classes),str(image),window.forms["paddy_merge"])
            self.assertEqual(dialog.windowTitle(),"Import public GIS")
            dialog.gis.setText(str(source));dialog.show()
            dialog.inspect();wait(dialog)
            self.assertEqual(dialog.field.currentData(),"land_type")
            self.assertEqual(dialog.values()["class_mapping"],{"100":"水田","200":"畑","900":""})
            dialog.out.setText(str(root/"prepared"));dialog.source_name.setText("Test parcel data")
            dialog.prepare();wait(dialog)
            self.assertEqual(dialog.output_path,root/"prepared/paddy_candidates.gpkg")
            review=PaddyReview(dialog.output_path,window.forms["paddy_merge"])
            review.show();app.processEvents()
            review.set_conditions(dict(target_class="水田"))
            self.assertEqual(review.proxy.rowCount(),1)
            with patch("paddy_review.QMessageBox.question",return_value=QMessageBox.StandardButton.Yes):
                review.adopt_visible_assigned()
            self.assertEqual(sum(r["properties"]["review"]==1 for r in review.records),1)
            review.clear_conditions()
            with patch("paddy_review.QMessageBox.question",return_value=QMessageBox.StandardButton.Yes):
                review.adopt_visible_assigned()
            adopted={r["properties"]["target_class"] for r in review.records if r["properties"]["review"]==1}
            self.assertEqual(adopted,{"水田","畑"})
            self.assertEqual(sum(r["properties"]["review"]==0 for r in review.records),1)
            review.undo_batch()
            self.assertEqual(sum(r["properties"]["review"]==1 for r in review.records),1)
            review.save_to(root/"reviewed.gpkg")
            # Closing a busy inspector cooperatively cancels its thread.
            other=PublicGISDialog(str(base),str(classes),parent=window.forms["paddy_merge"])
            other.gis.setText(str(source));other.show()
            def slow_inspect(**kwargs):
                while not kwargs["cancelled"]():
                    threading.Event().wait(.01)
                raise ImportCancelled()
            with patch("public_gis_dialog.inspect_public_gis",side_effect=slow_inspect):
                other.inspect();other.reject();wait(other)
            self.assertFalse(other.isVisible())
            window.close()


if __name__=="__main__":
    unittest.main()
