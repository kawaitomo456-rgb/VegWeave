"""Independent OSM/GSI transport proposals, explicit review, then safe integration."""
import argparse
from datetime import datetime, timezone
import json
import math
from functools import lru_cache
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
from itertools import chain

import fiona
import rasterio
from rasterio.windows import Window
from shapely.geometry import LineString, shape, mapping
from shapely.ops import unary_union, polygonize_full, transform
from shapely import set_precision
from shapely.strtree import STRtree
from pyproj import Transformer,CRS

from feature_engine import local_metric_geometry
from paddy_candidates import shape_metrics
from paddy_common import PROPERTIES, metadata_path, source_signature, write_parcels, load_metadata
from public_gis import footprint, create_preview, polygon_part
from supervised_core import read_classes
from gsi_road_surface import road_strips,polygon_parts

ROAD_WIDTHS = dict(motorway=24, motorway_link=16, trunk=20, trunk_link=14,
    primary=16, primary_link=12, secondary=14, secondary_link=11, tertiary=12,
    tertiary_link=10, unclassified=9, residential=9, living_street=8, service=7, road=8, track=5)
RAIL_WIDTHS = dict(rail=10, light_rail=10, tram=8, narrow_gauge=8, monorail=8, subway=10)
ATTRIBUTION = {
    'osm': '© OpenStreetMap contributors\nhttps://www.openstreetmap.org/copyright\nOpen Database License (ODbL)\n',
    'gsi': '出典：国土地理院 基盤地図情報（道路縁・道路構成線・軌道の中心線）\nhttps://service.gsi.go.jp/kiban/\n'}


@lru_cache(maxsize=32)
def coordinate_transform(source, target):
    return Transformer.from_crs(source, target, always_xy=True).transform


def reproject(geom, source, target):
    return transform(coordinate_transform(str(source), str(target)), geom)


def full_width(value):
    """OSM width describes the FULL width, not a buffer radius."""
    text = str(value or '').strip().lower()
    if not re.fullmatch(r'\d+(?:\.\d+)?\s*(?:m|metres?|meters?|ft|feet|foot|\')?', text):
        return None
    number = float(re.search(r'\d+(?:\.\d+)?', text)[0])
    if any(unit in text for unit in ('ft', 'feet', 'foot', "'")):
        number *= .3048
    return number if 1 <= number <= 50 else None


def tag(value):
    return str(value or '').strip().lower()


def osm_lines(area, metric, local=None, cache_dir=None, timeout=90):
    """All adapters yield metric lines plus original tags. Never infer masks as lines."""
    if local and Path(local).suffix.lower() == '.gpkg':
        for layer in fiona.listlayers(local):
            if layer not in ('roads', 'railways'):
                continue
            with fiona.open(local, layer=layer) as src:
                if not src.crs:
                    raise ValueError('Local OSM layer needs a CRS.')
                for feature in src:
                    if feature['geometry'] and feature['geometry']['type'] in ('LineString', 'MultiLineString'):
                        geom = reproject(shape(feature['geometry']), src.crs, metric)
                        if geom.intersects(area):
                            yield geom, dict(feature['properties']), f'{layer}/{feature.id}'
        return
    import osmnx as ox
    from osmnx._errors import InsufficientResponseError
    ox.settings.use_cache = True
    from vegetation_app import application_home
    cache_dir = cache_dir or application_home()/'osm_cache'
    ox.settings.cache_folder = str(cache_dir)
    ox.settings.requests_timeout = timeout
    # One public Overpass request with union tags. Server failures propagate.
    polygon = reproject(area, metric, 'EPSG:4326')
    tags = {'highway': list(ROAD_WIDTHS), 'railway': list(RAIL_WIDTHS)}
    try:
        frame = (ox.features_from_xml(local, polygon=polygon, tags=tags) if local
                 else ox.features_from_polygon(polygon, tags))
    except InsufficientResponseError as exc:
        # Only a successful response with no matching elements is empty.
        if 'No matching features' in str(exc):
            return
        raise
    for key, row in frame.iterrows():
        if row.geometry.geom_type in ('LineString', 'MultiLineString'):
            props = {k: v for k, v in row.items() if k != 'geometry' and v is not None and str(v) != 'nan'}
            yield reproject(row.geometry, frame.crs, metric), props, str(key)


def osm_polygons(lines, roads=True, rails=True, include_track=False, include_subway=False,
                 keep_tunnels=False, use_width=False, width_scale=1., rail_width=10.):
    for geom, props, source_id in lines:
        if not keep_tunnels and (tag(props.get('tunnel')) in ('yes', 'true', '1', 'tunnel', 'culvert', 'building_passage')
                or tag(props.get('location')) in ('underground', 'underwater')):
            continue
        for kind, field, enabled in (('road', 'highway', roads), ('railway', 'railway', rails)):
            value = tag(props.get(field))
            allowed = ROAD_WIDTHS if kind == 'road' else RAIL_WIDTHS
            if not enabled or value not in allowed or value == 'track' and not include_track or value == 'subway' and not include_subway:
                continue
            width = allowed[value] if kind == 'road' else rail_width
            if kind == 'railway':
                try:
                    if float(props.get('tracks', 1)) >= 2:
                        width = max(width, 16.)
                except (ValueError, TypeError):
                    pass
            if use_width:
                width = full_width(props.get('width')) or width
            width *= width_scale
            if not math.isfinite(width) or not 0 < width <= 200:
                raise ValueError('Estimated full width must be positive and at most 200 m.')
            extra = dict(props, estimated_full_width_m=width)
            yield geom.buffer(width/2), kind, source_id, extra


def local_name(name):
    return name.rsplit('}', 1)[-1]


def gsi_lines(path, area, metric, max_lines=500000,kinds=None):
    """FGD GML geographical posList uses latitude, longitude, including JGD2024."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.rglob('*.xml'))
    if not files:
        raise ValueError('No XML files found in the selected folder.')
    count = 0
    kinds=set(kinds or ('RdEdg','RdCompt','RailCL','RailTrCL'))
    source_bounds = {}
    for filename in files:
        print(f'GSI XML: {filename.name}', flush=True)
        # Root children are removed so large nationwide meshes do not accumulate in memory.
        context = ET.iterparse(filename, events=('start', 'end'))
        _, root = next(context)
        for event, element in context:
            name = local_name(element.tag)
            if event != 'end' or name not in ('RdEdg', 'RdCompt', 'RailCL', 'RailTrCL'):
                continue
            if name not in kinds:
                element.clear();root.clear();continue
            attrs = {local_name(c.tag): c.text for c in element if c.text and c.text.strip()}
            attrs['xml_file'] = str(filename.resolve())
            attrs['gml_type'] = name
            if tag(attrs.get('vis')) == '非表示':
                element.clear(); root.clear(); continue
            source_id = attrs.get('fid') or next((v for k, v in element.attrib.items() if local_name(k) == 'id'), '')
            for curve in (c for c in element.iter() if local_name(c.tag) in ('Curve', 'LineString')):
                srs = curve.get('srsName', '')
                lower = srs.lower()
                # GSI states JGD2024 and JGD2011 horizontal definitions are identical;
                # EPSG:6668 is the same horizontal CRS. Preserve original srsName in tags.
                if lower in ('fguuid:jgd2024.bl', 'fguuid:jgd2011.bl'):
                    crs = 'EPSG:6668'
                elif lower == 'fguuid:jgd2000.bl':
                    crs = 'EPSG:4612'
                else:
                    raise ValueError(f'Unsupported GSI coordinate reference {srs!r} in {filename.name}.')
                if crs not in source_bounds:
                    source_bounds[crs] = reproject(area,metric,crs).bounds
                attrs['srsName'] = srs
                for positions in (p for p in curve.iter() if local_name(p.tag) == 'posList'):
                    dimensions = int(positions.get('srsDimension', curve.get('srsDimension', '2')))
                    numbers = [float(v) for v in (positions.text or '').split()]
                    if dimensions != 2 or len(numbers) < 4 or len(numbers) % 2 or not all(map(math.isfinite, numbers)):
                        raise ValueError(f'Invalid GSI two-dimensional posList: {filename.name}/{source_id}')
                    points = [(numbers[i+1], numbers[i]) for i in range(0, len(numbers), 2)]
                    if not all(-180 <= x <= 180 and -90 <= y <= 90 for x, y in points):
                        raise ValueError(f'Invalid GSI latitude/longitude: {filename.name}')
                    left,bottom,right,top = source_bounds[crs]
                    xx,yy = zip(*points)
                    if max(xx)<left or min(xx)>right or max(yy)<bottom or min(yy)>top:
                        continue
                    line = reproject(LineString(points), crs, metric)
                    if line.intersects(area):
                        count += 1
                        if count > max_lines:
                            raise ValueError(f'More than {max_lines:,} source lines. Split the target area.')
                        yield line.intersection(area), name, str(source_id), dict(attrs)
            element.clear()
            root.clear()


def gsi_polygons(lines, snap_m=0., include_composition=False, roads=True, rails=True,
                 rail_width=10., max_width=30., surface_join_m=.05):
    edges = []
    rail = []
    for geom, kind, source_id, attrs in lines:
        if kind in ('RailCL', 'RailTrCL'):
            if rails:
                rail.append((geom.buffer(rail_width/2), 'railway', source_id, attrs))
        elif roads and (kind == 'RdEdg' or include_composition):
            edges.append(set_precision(geom, snap_m) if snap_m else geom)
    faces, cuts, dangles, invalid = polygonize_full(unary_union(edges)) if edges else (None, None, None, None)
    results = list(rail)
    surfaces, analysis = road_strips(edges,max_width=max_width,join_m=surface_join_m)
    for i,surface in enumerate(surfaces,1):
        results.append((surface,'road',f'paired_surface/{i}',dict(analysis,suggested=1)))
    return results, dict(cuts=cuts, dangles=dangles, invalid_rings=invalid,
        source_edges=unary_union(edges),closed_faces_diagnostic_only=faces)


def dissolve_transport(data):
    """Union each transport type separately; preserve every input in lineage files."""
    result=[];groups=[]
    for kind in ('road','railway'):
        indices=[i for i,item in enumerate(data) if item[1]==kind]
        if not indices:
            continue
        geometries=[data[i][0] for i in indices]
        tree=STRtree(geometries)
        united=unary_union(geometries)
        for n,geom in enumerate(polygon_parts(united),1):
            members=[indices[int(i)] for i in sorted(tree.query(geom,predicate='intersects'))]
            group_id=f'{kind}_union/{n}'
            groups.append(dict(group_id=group_id,kind=kind,source_indices=members))
            result.append((geom,kind,group_id,dict(dissolved=True,source_count=len(members),
                group_id=group_id,lineage_file='transport_groups.jsonl',
                source_id_sample=[data[i][2] for i in members[:10]],suggested=1)))
    return result,groups


def prepare_transport(classification, classes, out, source='osm', osm_file=None, xml_folder=None,
        image=None, road_name='道路', rail_name='鉄道', roads=True, rails=True,
        include_track=False, include_subway=False, keep_tunnels=False, use_width=False,
        width_scale=1., rail_width=10., priority='railway', snap_m=0., include_composition=False,
        max_width=30., context_m=100., max_parcels=50000, cache_dir=None, timeout=90,surface_join_m=.05,
        xml_roads=None,xml_railways=None):
    out = Path(out)
    if out.exists():
        raise ValueError('Choose a new output folder.')
    if source not in ATTRIBUTION or priority not in ('road', 'railway') or not (roads or rails):
        raise ValueError('Select a valid source, overlap priority and at least one transport type.')
    for name, number, low, high in [('width scale',width_scale,.01,10),('rail full width',rail_width,1,100),
            ('snap interval',snap_m,0,5),('context distance',context_m,0,1000),('suggested width',max_width,1,200),
            ('timeout',timeout,10,300),('candidate limit',max_parcels,1,50000),('surface seam correction',surface_join_m,0,1)]:
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f'{name} must be between {low} and {high}.')
    if not road_name.strip() or not rail_name.strip():
        raise ValueError('Road and railway class names cannot be blank.')
    legacy_xml=xml_folder if not (xml_roads or xml_railways) else None
    road_xml=xml_roads or legacy_xml
    rail_xml=xml_railways or legacy_xml
    if source=='gsi':
        for enabled,path,label in ((roads,road_xml,'road'),(rails,rail_xml,'railway')):
            if enabled and (not path or not Path(path).exists()):
                raise ValueError(f'Select the {label} XML file or folder, or disable that transport type.')
    names = read_classes(classes)
    with rasterio.open(classification) as src:
        if src.count != 1 or src.dtypes[0] != 'uint8' or src.nodata != 0 or not src.crs:
            raise ValueError('Use a semantic uint8 vegetation map with CRS and NoData=0.')
        metric, _, _, _ = local_metric_geometry(src, Window(0,0,src.width,src.height))
        area = reproject(footprint(src), src.crs, metric)
        context = area.buffer(context_m)
        if source == 'osm' and not osm_file and context.area > 500e6:
            raise ValueError('Online OSM request exceeds 500 km2. Split the area or use a local OSM file.')
        print(f'Transport source: {source}; reading source lines...', flush=True)
        diagnostics = {}
        if source == 'osm':
            data = list(osm_polygons(osm_lines(context,metric,osm_file,cache_dir,timeout),roads,rails,
                include_track,include_subway,keep_tunnels,use_width,width_scale,rail_width))
        else:
            road_lines=gsi_lines(road_xml,context,metric,kinds=('RdEdg','RdCompt')) if roads else ()
            rail_lines=gsi_lines(rail_xml,context,metric,kinds=('RailCL','RailTrCL')) if rails else ()
            data, diagnostics = gsi_polygons(chain(road_lines,rail_lines),snap_m,include_composition,
                roads,rails,rail_width,max_width,surface_join_m)
        if len(data)>500000:
            raise ValueError('More than 500,000 source polygons. Split the area before transport analysis.')
        source_data=data
        print(f'Transport: dissolving {len(data):,} source polygons separately for roads and railways...',flush=True)
        data,groups=dissolve_transport(source_data)
        if len(data) > max_parcels:
            raise ValueError(f'More than {max_parcels:,} dissolved candidates. Split the area; candidates are not silently discarded.')
        print(f'Transport: {len(data):,} source candidates; resolving road/rail overlap ({priority} priority)...', flush=True)
        # Resolve priority AFTER projection, so inserted boundary vertices have
        # the same coordinates in the saved CRS. A 0.1 mm clearance absorbs
        # floating-point overlay slivers without weakening conflict checks on
        # subsequently reviewed/edited polygons.
        projected_data=[(polygon_part(reproject(polygon_part(g.intersection(area)),metric,src.crs)),k,i,a)
            for g,k,i,a in data]
        dominant=unary_union([g for g,k,_,_ in projected_data if k==priority])
        output_crs=CRS.from_user_input(src.crs)
        clearance=(1e-9 if output_crs.is_geographic else .0001/output_crs.axis_info[0].unit_conversion_factor)
        priority_mask=dominant.buffer(clearance) if not dominant.is_empty else dominant
        records = []
        for geom, kind, source_id, attrs in projected_data:
            if kind != priority and not dominant.is_empty:
                geom = polygon_part(geom.difference(priority_mask))
            if geom.is_empty or geom.area <= 0:
                continue
            a, rect, aspect = shape_metrics(reproject(geom,src.crs,metric))
            props = {k: None for k in PROPERTIES}
            props.update(parcel_id=len(records)+1, review=0,
                target_class=road_name.strip() if kind == 'road' else rail_name.strip(),
                candidate=int(attrs.get('suggested',1)), area_m2=a, rect=rect, aspect=aspect,
                main_name='', class_mix='', source_type=f'{source}/{kind}', source_id=source_id,
                source_attr=json.dumps(attrs,ensure_ascii=False,default=str),
                reason=('向かい合う道路縁の間を道路面として推定。幅・道路側を写真で確認' if source == 'gsi' and kind == 'road'
                    else '中心線を推定幅で面に変換。幅・位置を写真で確認'), note='')
            records.append(dict(geometry=mapping(geom),properties=props))
        transport = dict(source=source, imported_at=datetime.now(timezone.utc).isoformat(),
            source_path=(str(Path(osm_file).resolve()) if osm_file else 'OSM Overpass via OSMnx') if source=='osm' else 'Separate road/railway XML inputs',
            source_paths=({'road_xml':str(Path(road_xml).resolve()) if roads else None,
                'railway_xml':str(Path(rail_xml).resolve()) if rails else None} if source=='gsi' else {}),
            dissolution=dict(by='transport_type',source_polygons=len(source_data),dissolved_polygons=len(data)),
            priority_clearance_coordinate_units=clearance,
            lineage_files=[str((out/name).resolve()) for name in ('transport_sources.jsonl','transport_groups.jsonl')],
            attribution=ATTRIBUTION[source], priority=priority, parameters=dict(roads=roads,rails=rails,
            use_width=use_width,width_scale=width_scale,rail_width=rail_width,snap_m=snap_m,
            include_composition=include_composition,max_width=max_width,surface_join_m=surface_join_m,context_m=context_m,
            include_track=include_track,include_subway=include_subway,keep_tunnels=keep_tunnels,
            road_surface_method='paired_road_edges' if source=='gsi' else 'buffered_centerlines',
            railway_surface_method='buffered_centerlines'))
        info = dict(complete=True, classification=source_signature(classification,src),
            classes=str(Path(classes).resolve()),crs=src.crs.to_string(),count=len(records),
            suggested=sum(r['properties']['candidate'] for r in records),transport=transport,
            note='All candidates are unreviewed. Only explicitly adopted candidates can be integrated.')
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.transport_',dir=out.parent) as scratch:
            prepared = Path(scratch)/'prepared'; prepared.mkdir()
            info.update(create_preview(src,image,prepared,names))
            target = prepared/'transport_candidates.gpkg'
            write_parcels(target,records,src.crs)
            with (prepared/'transport_sources.jsonl').open('w',encoding='utf8') as stream:
                for index,(_,kind,source_id,attributes) in enumerate(source_data):
                    stream.write(json.dumps(dict(source_index=index,kind=kind,source_id=source_id,attributes=attributes),ensure_ascii=False,default=str)+'\n')
            with (prepared/'transport_groups.jsonl').open('w',encoding='utf8') as stream:
                for group in groups:
                    stream.write(json.dumps(group,ensure_ascii=False)+'\n')
            if diagnostics:
                path = prepared/'road_edge_diagnostics.gpkg'
                for layer, geom in diagnostics.items():
                    with fiona.open(path,'w',driver='GPKG',layer=layer,crs_wkt=metric.to_wkt(),
                            schema=dict(geometry='Unknown',properties={'issue':'str'})) as dst:
                        if geom is not None and not geom.is_empty:
                            parts=geom.geoms if hasattr(geom,'geoms') else [geom]
                            dst.writerecords(dict(geometry=mapping(g),properties={'issue':layer}) for g in parts)
            metadata_path(target).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
            (prepared/'transport_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
            (prepared/'SOURCE_DATA.txt').write_text(ATTRIBUTION[source]+'\n加工内容：対象範囲で切り取り、道路・鉄道の候補を作成。全候補は未採用です。\n',encoding='utf8')
            prepared.rename(out)
    print(f'Transport proposals: {len(records):,}; all unreviewed. {out}', flush=True)
    if not records:
        print('No supported road-edge pairs or matching transport lines. Inspect diagnostics, maximum edge spacing and source coverage.',flush=True)
    return info


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation',choices=('prepare','merge'),default='prepare')
    for key in ('classification','classes','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--source',choices=('osm','gsi'),default='osm')
    for key in ('osm-file','xml-folder','xml-roads','xml-railways','image','cache-dir','candidates'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--road-name',default='道路'); p.add_argument('--rail-name',default='鉄道')
    p.add_argument('--priority',choices=('road','railway'),default='railway')
    for key, default in (('width-scale',1.),('rail-width',10.),('snap-m',0.),('max-width',30.),('context-m',100.),('surface-join-m',.05)):
        p.add_argument('--'+key,type=float,default=default)
    for key, default in (('max-parcels',50000),('timeout',90)):
        p.add_argument('--'+key,type=int,default=default)
    for key in ('roads','rails','include-track','include-subway','keep-tunnels','use-width','include-composition'):
        p.add_argument('--'+key,action='store_true')
    p.add_argument('--raster-format',choices=('tif','png'),default='tif')
    p.add_argument('--vector-format',choices=('gpkg','geojson','shp'),default='gpkg')
    return p.parse_args()


def main():
    values = vars(arguments()); operation = values.pop('operation')
    candidates = values.pop('candidates')
    raster_format = values.pop('raster_format'); vector_format = values.pop('vector_format')
    if operation == 'prepare':
        prepare_transport(**values)
    else:
        if not candidates or not load_metadata(candidates).get('transport'):
            raise ValueError('Select reviewed transport candidates with their .paddy.json metadata file.')
        from paddy_merge import merge_paddy
        merge_paddy(values['classification'],values['classes'],candidates,values['out'],
            paddy_name=values['road_name'],raster_format=raster_format,vector_format=vector_format,
            output_stem='vegetation_with_transport')


if __name__ == '__main__':
    main()
