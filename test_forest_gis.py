"""Per-polygon species fallback, editable classes, provenance and safe integration."""
import hashlib
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import fiona
import numpy as np
import rasterio
from shapely.geometry import box,mapping

from forest_gis import choose_species,forest_schema,import_forest_gis,inspect_forest_gis,merge_forest,species_name,clean_boundary_roundoff
from public_gis import ImportCancelled
from paddy_common import read_parcels,load_metadata,save_review
from test_paddy import fixture


def forest_fixture(root):
    image,base,classes,_,data=fixture(root)
    gis=root/'forest.gpkg'
    pairs=[('スギ','マツ類'),('カラマツ','マツ類'),('','ヒノキ類'),('不明','その他L'),
        ('その他','その他'),('01','マツ類'),(None,None)]
    schema=dict(geometry='Polygon',properties={'樹種':'str','解析樹種':'str','樹種ID':'int','森林計測年':'str'})
    with fiona.open(gis,'w',driver='GPKG',layer='tree_species',crs='EPSG:32654',schema=schema) as dst:
        for i,(primary,analysis) in enumerate(pairs):
            dst.write(dict(geometry=mapping(box(380010+i*20,3949920,380025+i*20,3949945)),
                properties={'樹種':primary,'解析樹種':analysis,'樹種ID':i+1,'森林計測年':'2020-01-01'}))
    with fiona.open(gis,'w',driver='GPKG',layer='layer_styles',schema=dict(geometry='None',properties={'style':'str'})) as dst:
        dst.write(dict(geometry=None,properties={'style':'not a polygon'}))
    return image,base,classes,gis,data


class ForestTests(unittest.TestCase):
    def test_primary_species_then_analysis_and_no_id_guessing(self):
        for value in (None,'','　','その他','不明','N/A','NULL','01',99,'１'):
            self.assertEqual(species_name(value),'')
        self.assertEqual(species_name('その他N'),'その他N')
        self.assertEqual(species_name(' その他L '),'その他L')
        self.assertEqual(choose_species({'樹種':'アカマツ','解析樹種':'マツ類'},'樹種','解析樹種'),('アカマツ','樹種','species'))
        self.assertEqual(choose_species({'樹種':'','解析樹種':'ヒノキ類'},'樹種','解析樹種'),('ヒノキ類','解析樹種','analysis'))
        self.assertEqual(choose_species({'樹種':'その他','解析樹種':'その他'},'樹種','解析樹種'),('','','unresolved'))

    def test_roundoff_boundaries_are_normalized_but_meaningful_overlaps_remain(self):
        def records(second_left):
            return [dict(geometry=mapping(box(380000,3949900,380010,3949910)),properties={'parcel_id':1}),
                dict(geometry=mapping(box(second_left,3949900,380020,3949910)),properties={'parcel_id':2})]
        from shapely.geometry import shape
        tiny=records(380010-1e-8)
        report=clean_boundary_roundoff(tiny,'EPSG:32654','EPSG:32654')
        self.assertEqual(report['adjusted_pairs'],1)
        self.assertEqual(shape(tiny[0]['geometry']).intersection(shape(tiny[1]['geometry'])).area,0)
        genuine=records(380009)
        report=clean_boundary_roundoff(genuine,'EPSG:32654','EPSG:32654')
        self.assertEqual(report['adjusted_pairs'],0)
        self.assertAlmostEqual(shape(genuine[0]['geometry']).intersection(shape(genuine[1]['geometry'])).area,10)

    def test_import_per_record_mapping_unknowns_and_original_attributes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);image,base,classes,gis,_=forest_fixture(root)
            before=hashlib.sha256(gis.read_bytes()).hexdigest()
            info=import_forest_gis(gis,base,classes,root/'prepared',image=image,class_mapping={'スギ':'スギ林','ヒノキ類':''})
            self.assertEqual(info['count'],7)
            self.assertEqual(info['forest_gis']['resolution_counts'],dict(species=2,analysis=3,unresolved=2))
            rows,_,_=read_parcels(root/'prepared/forest_candidates.gpkg')
            self.assertEqual([r['properties']['target_class'] for r in rows],['スギ林','カラマツ','','その他L','','マツ類',''])
            self.assertTrue(all(r['properties']['review']==0 for r in rows))
            self.assertEqual(rows[0]['properties']['source_type'],'樹種=スギ')
            self.assertEqual(rows[3]['properties']['source_type'],'解析樹種=その他L')
            self.assertIn('森林計測年',rows[0]['properties']['source_attr'])
            self.assertEqual(before,hashlib.sha256(gis.read_bytes()).hexdigest())

    def test_layer_selection_inspection_limit_and_fallback_only_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,_,gis,_=forest_fixture(root)
            info=inspect_forest_gis(gis,classification=base,limit=2)
            self.assertEqual(info['layers'],['tree_species'])
            self.assertTrue(info['truncated']);self.assertEqual(info['sampled'],2)
            self.assertEqual(info['preferred'],'樹種');self.assertEqual(info['analysis_preferred'],'解析樹種')
            with self.assertRaisesRegex(ValueError,'polygon layer'):forest_schema(gis,'layer_styles')
            path=root/'analyzed.gpkg'
            with fiona.open(path,'w',driver='GPKG',layer='樹種ポリゴン',crs='EPSG:32654',
                    schema=dict(geometry='MultiPolygon',properties={'解析樹種':'str'})) as dst:
                from shapely.geometry import MultiPolygon
                dst.write(dict(geometry=mapping(MultiPolygon([box(380020,3949920,380040,3949940)])),properties={'解析樹種':'スギ'}))
            self.assertEqual(forest_schema(path)['preferred'],'')
            self.assertEqual(inspect_forest_gis(path)['resolution_counts'],{'analysis':1})

    def test_adopted_only_merge_preserves_nodata_existing_map_and_species(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,classes,gis,original=forest_fixture(root)
            import_forest_gis(gis,base,classes,root/'prepared')
            path=root/'prepared/forest_candidates.gpkg';rows,crs,schema=read_parcels(path)
            for row in rows:
                if row['properties']['target_class']:row['properties']['review']=1
            reviewed=root/'reviewed.gpkg';save_review(path,reviewed,rows,crs,schema)
            result=merge_forest(base,classes,reviewed,root/'merged')
            self.assertTrue(result['complete']);self.assertEqual(len(result['applied_classes']),5)
            self.assertEqual(result['forest_gis']['analysis_field'],'解析樹種')
            with rasterio.open(root/'merged/vegetation_with_forest.tif') as src:
                merged=src.read(1);np.testing.assert_array_equal(merged[original==0],0)
                np.testing.assert_array_equal(merged[:20],original[:20])
            with rasterio.open(base) as src:np.testing.assert_array_equal(src.read(1),original)
            self.assertTrue((root/'merged/forest_merge_info.json').is_file())
            self.assertIn('森林GIS',(root/'merged/SOURCE_DATA.txt').read_text('utf8'))

    def test_missing_field_cancel_no_adoption_and_limit_leave_no_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,classes,gis,_=forest_fixture(root)
            with self.assertRaisesRegex(ValueError,'Species field not found'):
                import_forest_gis(gis,base,classes,root/'bad',species_field='not a field')
            with self.assertRaises(ImportCancelled):
                import_forest_gis(gis,base,classes,root/'cancel',cancelled=lambda:True)
            with self.assertRaisesRegex(ValueError,'public parcels overlap'):
                import_forest_gis(gis,base,classes,root/'limit',max_parcels=1)
            self.assertFalse((root/'limit').exists());self.assertFalse((root/'cancel').exists())
            import_forest_gis(gis,base,classes,root/'prepared')
            with self.assertRaisesRegex(ValueError,'No adopted'):
                merge_forest(base,classes,root/'prepared/forest_candidates.gpkg',root/'none')

    def test_forest_gui_inspect_edit_fallback_and_batch_adoption(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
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
            root=Path(folder);image,base,classes,gis,_=forest_fixture(root)
            window=MainWindow();window.change_language('en')
            dialog=PublicGISDialog(str(base),str(classes),str(image),window.forms['forest'],forest=True)
            dialog.gis.setText(str(gis));dialog.show();dialog.inspect();wait(dialog)
            self.assertEqual(dialog.windowTitle(),'Import forest GIS')
            self.assertEqual(dialog.field.currentData(),'樹種')
            self.assertEqual(dialog.analysis_field.currentData(),'解析樹種')
            dialog.field.setCurrentIndex(0);wait(dialog)
            self.assertEqual(dialog.values()['species_field'],'')
            self.assertEqual(dialog.inspection['resolution_counts'].get('species',0),0)
            dialog.field.setCurrentIndex(dialog.field.findData('樹種'));wait(dialog)
            for row in range(dialog.mapping.rowCount()):
                if dialog.mapping.item(row,0).text()=='スギ':dialog.mapping.item(row,1).setText('スギ林')
            dialog.out.setText(str(root/'gui_prepared'));dialog.prepare();wait(dialog)
            self.assertEqual(dialog.output_path,root/'gui_prepared/forest_candidates.gpkg')
            review=PaddyReview(dialog.output_path,window.forms['forest']);review.show();app.processEvents()
            self.assertEqual(review.windowTitle(),'Review forest parcels')
            review.select_source_row(0);app.processEvents()
            self.assertIn('2020-01-01',review.detail.text())
            self.assertNotIn('水田',[review.class_box.itemText(i) for i in range(review.class_box.count())])
            with patch('paddy_review.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes):
                review.adopt_visible_assigned()
            self.assertEqual(sum(r['properties']['review']==1 for r in review.records),5)
            self.assertEqual(sum(r['properties']['review']==0 for r in review.records),2)
            review.save_to(root/'gui_reviewed.gpkg')
            self.assertTrue(load_metadata(root/'gui_reviewed.gpkg')['forest_gis'])
            window.close()


if __name__=='__main__':unittest.main()
