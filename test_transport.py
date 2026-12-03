"""Selected-source isolation, widths, GML topology, review and lossless integration."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fiona
import numpy as np
import rasterio
from shapely.geometry import LineString, box, mapping, shape

from test_paddy import fixture
from transport import full_width, osm_polygons, gsi_lines, gsi_polygons, reproject, prepare_transport
from paddy_common import read_parcels, save_review, load_metadata
from paddy_merge import merge_paddy
from gui_jobs import build_arguments, defaults


def osm_fixture(root):
    path=root/'osm.gpkg'
    for layer,field,value,line in [('roads','highway','residential',LineString([(380010,3949960),(380150,3949960)])),
            ('railways','railway','rail',LineString([(380080,3949910),(380080,3949990)]))]:
        with fiona.open(path,'w',driver='GPKG',layer=layer,crs='EPSG:32654',
                schema=dict(geometry='LineString',properties={field:'str','width':'str'})) as dst:
            dst.write(dict(geometry=mapping(line),properties={field:value,'width':'6'}))
    return path


def xml_fixture(root):
    folder=root/'xml';folder.mkdir()
    ring=box(380020,3949930,380140,3949940).exterior
    line=reproject(ring,'EPSG:32654','EPSG:6668')
    pos=' '.join(f'{y:.12f} {x:.12f}' for x,y in line.coords)
    # New GSI naming and namespace prefix are both supported. Separate open edge
    # must stay diagnostic rather than becoming a buffered road polygon.
    text=f'''<Dataset xmlns:gml="http://www.opengis.net/gml/3.2" xmlns="http://fgd.gsi.go.jp/spec/2008/FGD_GMLSchema">
    <RdEdg gml:id="edge1"><fid>sample1</fid><loc><gml:Curve srsName="fguuid:jgd2024.bl"><gml:segments><gml:LineStringSegment><gml:posList>{pos}</gml:posList></gml:LineStringSegment></gml:segments></gml:Curve></loc><type>真幅道路</type></RdEdg>
    </Dataset>'''
    (folder/'RdEdg.xml').write_text(text,encoding='utf8')
    return folder


class TransportTests(unittest.TestCase):
    def test_osm_full_width_and_exclusion(self):
        self.assertAlmostEqual(full_width('10 ft'),3.048)
        self.assertEqual(full_width('8 m'),8)
        for value in ('6;8','unknown','-4','100','nan'):
            self.assertIsNone(full_width(value))
        line=LineString([(0,0),(100,0)])
        items=[(line,dict(highway='residential',width='6'),'a'),
            (line,dict(highway='residential',tunnel='yes'),'b'),
            (line,dict(highway='track'),'c'),(line,dict(railway='subway',location='underground'),'d')]
        rows=list(osm_polygons(items,use_width=True))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][3]['estimated_full_width_m'],6)
        self.assertAlmostEqual(rows[0][0].bounds[3],3)
        self.assertEqual(len(list(osm_polygons(items,include_track=True,include_subway=True,keep_tunnels=True))),4)

    def test_gsi_closed_faces_and_unclosed_diagnostics(self):
        ring=box(0,0,100,10).exterior
        open_line=LineString([(200,0),(200,20)])
        data,diagnostics=gsi_polygons([(ring,'RdEdg','a',{}),(open_line,'RdEdg','b',{})])
        self.assertEqual(len(data),1)
        self.assertEqual(data[0][0].area,1000)
        self.assertFalse(diagnostics['dangles'].is_empty)
        # Composition lines are not silently added.
        data,_=gsi_polygons([(ring,'RdCompt','a',{})])
        self.assertEqual(data,[])
        data,_=gsi_polygons([(ring,'RdCompt','a',{})],include_composition=True)
        self.assertEqual(len(data),1)

    def test_gsi_actual_axis_order_new_datum_and_source_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);image,base,names,_,_=fixture(root)
            xml=xml_fixture(root)
            rows=list(gsi_lines(xml,box(379000,3949000,381000,3951000),'EPSG:32654'))
            self.assertEqual(len(rows),1)
            self.assertAlmostEqual(rows[0][0].bounds[0],380020,places=4)
            self.assertEqual(rows[0][3]['srsName'],'fguuid:jgd2024.bl')
            with patch('transport.osm_lines',side_effect=AssertionError('OSM must not be used')):
                info=prepare_transport(base,names,root/'gsi',source='gsi',xml_folder=xml,image=image)
            self.assertEqual(info['count'],1)
            records,_,_=read_parcels(root/'gsi/transport_candidates.gpkg')
            self.assertEqual(records[0]['properties']['review'],0)
            self.assertAlmostEqual(records[0]['properties']['area_m2'],1200,places=2)
            self.assertEqual(info['transport']['source'],'gsi')
            self.assertTrue((root/'gsi/road_edge_diagnostics.gpkg').is_file())

    def test_local_osm_review_overlap_priority_and_integration(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,names,_,original=fixture(root)
            local=osm_fixture(root)
            with patch('transport.gsi_lines',side_effect=AssertionError('GSI must not be used')):
                info=prepare_transport(base,names,root/'proposals',osm_file=local,use_width=True)
            path=root/'proposals/transport_candidates.gpkg'
            rows,crs,schema=read_parcels(path)
            self.assertEqual(len(rows),2)
            self.assertTrue(all(r['properties']['review']==0 for r in rows))
            self.assertLess(shape(rows[0]['geometry']).intersection(shape(rows[1]['geometry'])).area,1e-6)
            with self.assertRaisesRegex(ValueError,'No adopted'):
                merge_paddy(base,names,path,root/'none')
            for row in rows:
                row['properties']['review']=1
            reviewed=root/'reviewed.gpkg';save_review(path,reviewed,rows,crs,schema)
            result=merge_paddy(base,names,reviewed,root/'merged',output_stem='vegetation_with_transport')
            self.assertTrue(result['complete'])
            self.assertIn('道路',result['applied_classes']);self.assertIn('鉄道',result['applied_classes'])
            self.assertEqual(result['transport']['source'],'osm')
            with rasterio.open(root/'merged/vegetation_with_transport.tif') as src:
                merged=src.read(1)
                np.testing.assert_array_equal(merged[original==0],0)
                np.testing.assert_array_equal(merged[:5],original[:5])
            self.assertIn('OpenStreetMap',(root/'merged/SOURCE_DATA.txt').read_text('utf8'))
            with rasterio.open(base) as src:
                np.testing.assert_array_equal(src.read(1),original)

    def test_empty_gsi_has_diagnostics_and_cannot_be_adopted(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,names,_,_=fixture(root)
            xml=xml_fixture(root)
            with patch('transport.gsi_lines',return_value=iter([(LineString([(380010,3949950),(380030,3949950)]),'RdEdg','x',{})])):
                info=prepare_transport(base,names,root/'empty',source='gsi',xml_folder=xml)
            self.assertEqual(info['count'],0)
            self.assertTrue((root/'empty/road_edge_diagnostics.gpkg').is_file())

    def test_gui_selected_source_and_mode_ignore_stale_inputs(self):
        values=defaults('transport');values.update(classification='base',classes='names',out='new',
            xml_folder='stale missing XML',osm_file='',operation='prepare',source='osm')
        args=build_arguments('transport',values,False)
        self.assertNotIn('--xml-folder',args)
        self.assertIn('--roads',args);self.assertIn('--rails',args)
        values.update(operation='merge',candidates='reviewed',osm_file='stale missing OSM')
        args=build_arguments('transport',values,False)
        self.assertNotIn('--source',args);self.assertNotIn('--osm-file',args)
        self.assertIn('--candidates',args)
        values.update(operation='prepare',source='gsi',xml_folder='')
        with self.assertRaises(ValueError):
            build_arguments('transport',values,False)

    def test_old_xml_enclosed_face_candidates_cannot_be_integrated(self):
        from paddy_common import metadata_path
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,names,_,_=fixture(root)
            info=prepare_transport(base,names,root/'prepared',source='gsi',xml_folder=xml_fixture(root))
            path=root/'prepared/transport_candidates.gpkg'
            rows,crs,schema=read_parcels(path)
            for row in rows:
                row['properties']['review']=1
            reviewed=root/'reviewed.gpkg';save_review(path,reviewed,rows,crs,schema)
            metadata=load_metadata(reviewed)
            metadata['transport']['parameters'].pop('road_surface_method')
            metadata_path(reviewed).write_text(json.dumps(metadata,ensure_ascii=False),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'old enclosed-face method'):
                merge_paddy(base,names,reviewed,root/'merged')
            self.assertFalse((root/'merged').exists())

    def test_review_button_switches_only_transport_to_merge(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QDialog, QApplication
        from gui_app import create_application, MainWindow
        app=QApplication.instance() or create_application([])
        window=MainWindow()
        try:
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder);target=root/'prepared';target.mkdir()
                candidate=target/'transport_candidates.gpkg';candidate.touch()
                form=window.forms['transport']
                form.apply_values(dict(operation='prepare',source='gsi',out=str(target)))
                self.assertFalse(form.rows['osm_file'].isEnabled())
                self.assertTrue(form.rows['xml_roads'].isEnabled())
                self.assertTrue(form.rows['xml_railways'].isEnabled())
                old=window.forms['paddy_merge'].values()
                with patch('paddy_review.PaddyReview') as dialog:
                    dialog.return_value.exec.return_value=QDialog.DialogCode.Accepted
                    dialog.return_value.saved_path=root/'reviewed.gpkg'
                    form.review_candidates()
                self.assertEqual(form.values()['operation'],'merge')
                self.assertEqual(form.values()['candidates'],str(root/'reviewed.gpkg'))
                self.assertNotEqual(form.values()['out'],str(target))
                self.assertEqual(window.forms['paddy_merge'].values(),old)
                self.assertFalse(form.rows['xml_roads'].isEnabled())
                self.assertFalse(form.rows['xml_railways'].isEnabled())
                self.assertTrue(form.rows['candidates'].isEnabled())
        finally:
            window.close()


if __name__=='__main__':
    unittest.main()
