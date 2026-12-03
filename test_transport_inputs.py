"""Parallel-carriageway union and independent road-edge/rail-centerline inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fiona
import numpy as np
import rasterio
from shapely.affinity import translate
from shapely.geometry import LineString,shape,mapping
from shapely.ops import unary_union

from test_paddy import fixture
from test_transport import xml_fixture
from transport import dissolve_transport,osm_polygons,gsi_polygons,prepare_transport,reproject
from paddy_common import read_parcels,save_review
from paddy_merge import merge_paddy
from gui_jobs import defaults,build_arguments


def railway_xml(root):
    folder=root/'rail_xml';folder.mkdir()
    line=reproject(LineString([(380080,3949910),(380080,3949990)]),'EPSG:32654','EPSG:6668')
    pos=' '.join(f'{y:.12f} {x:.12f}' for x,y in line.coords)
    path=folder/'RailCL.xml'
    path.write_text('<Dataset xmlns:gml="http://www.opengis.net/gml/3.2"><RailCL><fid>rail1</fid>'+
        '<loc><gml:Curve srsName="fguuid:jgd2011.bl"><gml:segments><gml:LineStringSegment>'+
        f'<gml:posList>{pos}</gml:posList></gml:LineStringSegment></gml:segments></gml:Curve></loc>'+
        '<type>普通鉄道</type></RailCL></Dataset>',encoding='utf8')
    return path


class TransportInputTests(unittest.TestCase):
    def test_overlapping_parallel_roads_and_railways_dissolve_with_lineage(self):
        lines=[(LineString([(0,y),(100,y)]),dict(highway='residential',width='8'),f'road{y}') for y in (0,4)]
        lines += [(LineString([(x,-20),(x,30)]),dict(railway='rail',width='8'),f'rail{x}') for x in (45,49)]
        raw=list(osm_polygons(lines,use_width=True));rows,groups=dissolve_transport(raw)
        self.assertEqual(len(rows),2)
        self.assertEqual({r[1] for r in rows},{'road','railway'})
        self.assertEqual(sorted(i for g in groups for i in g['source_indices']),[0,1,2,3])
        for geom,kind,_,attrs in rows:
            expected=unary_union([item[0] for item in raw if item[1]==kind])
            self.assertLess(geom.symmetric_difference(expected).area,1e-7)
            self.assertEqual(attrs['source_count'],2)

    def test_osm_overlaps_prepare_as_one_road_and_merge_without_stopping(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,names,_,original=fixture(root)
            lines=[(LineString([(380020,y),(380140,y)]),dict(highway='residential',width='8'),str(y)) for y in (3949960,3949964)]
            with patch('transport.osm_lines',return_value=iter(lines)):
                info=prepare_transport(base,names,root/'prepared',rails=False,use_width=True)
            self.assertEqual(info['count'],1)
            self.assertEqual(info['transport']['dissolution']['source_polygons'],2)
            origins=[json.loads(s) for s in (root/'prepared/transport_sources.jsonl').read_text('utf8').splitlines()]
            self.assertEqual(len(origins),2)
            path=root/'prepared/transport_candidates.gpkg';rows,crs,schema=read_parcels(path)
            rows[0]['properties']['review']=1
            # Also accept legacy/manual overlapping records with the SAME class.
            other=copy.deepcopy(rows[0]);other['properties']['parcel_id']=2
            other['geometry']=mapping(translate(shape(other['geometry']),xoff=2))
            rows.append(other)
            reviewed=root/'reviewed.gpkg';save_review(path,reviewed,rows,crs,schema)
            result=merge_paddy(base,names,reviewed,root/'merged',output_stem='vegetation_with_transport')
            self.assertTrue(result['complete'])
            self.assertFalse((root/'merged/parcel_conflicts.csv').exists())
            with fiona.open(root/'merged/vegetation_with_transport.gpkg') as src:
                roads=[f for f in src if f['properties']['class_name']=='道路']
                self.assertEqual(len(roads),1)
            with rasterio.open(root/'merged/vegetation_with_transport.tif') as src:
                np.testing.assert_array_equal(src.read(1)[original==0],0)

    def test_xml_railway_is_buffered_centerline_not_opposing_edges(self):
        line=LineString([(0,0),(100,0)])
        for kind in ('RailCL','RailTrCL'):
            rows,_=gsi_polygons([(line,kind,'r',{})],roads=False,rail_width=8)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0][1],'railway')
            self.assertEqual(rows[0][0].bounds,(-4.,-4.,104.,4.))

    def test_separate_xml_folder_and_file_and_rail_only_with_disabled_missing_road(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,names,_,_=fixture(root)
            road=xml_fixture(root);rail=railway_xml(root)
            info=prepare_transport(base,names,root/'both',source='gsi',xml_roads=road,xml_railways=rail,rail_width=8)
            rows,_,_=read_parcels(root/'both/transport_candidates.gpkg')
            self.assertEqual({r['properties']['source_type'] for r in rows},{'gsi/road','gsi/railway'})
            self.assertEqual(info['transport']['source_paths']['road_xml'],str(road.resolve()))
            self.assertEqual(info['transport']['source_paths']['railway_xml'],str(rail.resolve()))
            rail_geom=shape(next(r['geometry'] for r in rows if r['properties']['source_type']=='gsi/railway'))
            self.assertAlmostEqual(rail_geom.bounds[0],380076,places=4)
            self.assertAlmostEqual(rail_geom.bounds[2],380084,places=4)
            self.assertEqual(shape(rows[0]['geometry']).intersection(shape(rows[1]['geometry'])).area,0)
            for row in rows:row['properties']['review']=1
            source=root/'both/transport_candidates.gpkg'
            _,crs,schema=read_parcels(source)
            reviewed=root/'both_reviewed.gpkg';save_review(source,reviewed,rows,crs,schema)
            merged=merge_paddy(base,names,reviewed,root/'both_merged',output_stem='vegetation_with_transport',
                raster_format='png',vector_format='geojson')
            self.assertTrue(merged['complete'])
            info=prepare_transport(base,names,root/'rail_only',source='gsi',roads=False,
                xml_roads=root/'missing.xml',xml_railways=rail,rail_width=8)
            self.assertEqual(info['count'],1)
            self.assertIsNone(info['transport']['source_paths']['road_xml'])

    def test_gui_requires_only_selected_xml_inputs_and_checks_files_or_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,base,names,_,_=fixture(root)
            values=defaults('transport');values.update(classification=str(base),classes=str(names),out=str(root/'new'),source='gsi',
                roads=False,rails=True,xml_roads='missing road',xml_railways=str(railway_xml(root)))
            args=build_arguments('transport',values)
            self.assertIn('--xml-railways',args);self.assertNotIn('--xml-roads',args)
            values['roads']=True
            with self.assertRaises(ValueError):build_arguments('transport',values)
            values['xml_roads']=str(xml_fixture(root))
            args=build_arguments('transport',values)
            self.assertIn('--xml-roads',args)
            values['xml_railways']=''
            with self.assertRaises(ValueError):build_arguments('transport',values)


if __name__=='__main__':
    unittest.main()
