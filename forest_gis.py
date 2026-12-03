"""Forest species polygons: primary species, then analyzed species, then unassigned."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import re
import tempfile
import unicodedata

import fiona
import rasterio
from pyproj import CRS,Transformer
from shapely.geometry import shape,mapping
from shapely.ops import transform,unary_union
from shapely.strtree import STRtree

from public_gis import checkpoint,public_features,import_public_gis
from paddy_common import load_metadata,read_parcels,write_parcels,metadata_path
from paddy_candidates import shape_metrics
from feature_engine import local_metric_geometry
from rasterio.windows import Window
from public_gis import polygon_part

UNKNOWN={'','none','null','nan','n/a','na','unknown','不明','未判明','未設定','未入力','未分類','未判定',
    'なし','不詳','その他','樹種不明','未調査','データなし','値なし','-','--','―','ー','?'}


def species_name(value):
    if value is None:
        return ''
    text=unicodedata.normalize('NFKC',str(value)).strip()
    if text.casefold() in UNKNOWN or re.fullmatch(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',text):
        return ''
    return text


def choose_species(attributes,species_field,analysis_field):
    primary=species_name(attributes.get(species_field)) if species_field else ''
    analyzed=species_name(attributes.get(analysis_field)) if analysis_field else ''
    if primary:
        return primary,species_field,'species'
    if analyzed:
        return analyzed,analysis_field,'analysis'
    return '','','unresolved'


def forest_schema(gis,layer=None,species_field=None,analysis_field=None,require_fields=False):
    layers=[]
    for name in fiona.listlayers(gis):
        with fiona.open(gis,layer=name) as src:
            if src.schema['geometry'] in ('Polygon','MultiPolygon','3D Polygon','3D MultiPolygon','Unknown'):
                layers.append(name)
    selected=layer or (layers[0] if layers else None)
    if not selected or selected not in layers:
        raise ValueError('Select a polygon layer in the forest GIS; attribute/style tables cannot be used.')
    with fiona.open(gis,layer=selected) as src:
        if not src.crs:
            raise ValueError('Forest GIS polygons need a defined CRS.')
        fields=list(src.schema['properties'])
    def select(explicit,defaults):
        if explicit is not None:
            if explicit and explicit not in fields:
                raise ValueError(f'Species field not found: {explicit}')
            return explicit
        return next((name for name in defaults if name in fields),'')
    primary=select(species_field,('樹種','樹種名','tree_species','species'))
    analysis=select(analysis_field,('解析樹種','解析樹種名','analyzed_species','analysis_species'))
    if require_fields and not primary and not analysis:
        raise ValueError('No species-name fields found. Select the primary and/or analyzed species text fields.')
    return dict(layers=layers,layer=selected,fields=fields,preferred=primary,analysis_preferred=analysis)


def inspect_forest_gis(path,layer=None,classification=None,species_field=None,analysis_field=None,
        limit=50000,cancelled=None,progress=None):
    checkpoint(cancelled)
    info=forest_schema(path,layer,species_field,analysis_field)
    counts=Counter();uses=Counter();sampled=0;truncated=False
    with ExitStack() as stack:
        vector=stack.enter_context(fiona.open(path,layer=info['layer']))
        src=stack.enter_context(rasterio.open(classification)) if classification else None
        iterator=public_features(vector,src) if src else iter(vector)
        for feature in iterator:
            checkpoint(cancelled)
            if sampled>=limit:
                truncated=True;break
            name,field,kind=choose_species(feature['properties'],info['preferred'],info['analysis_preferred'])
            counts[name]+=1;uses[kind]+=1;sampled+=1
            if progress and sampled%1000==0:
                progress(f'Forest GIS: inspected {sampled:,} polygons')
    info.update(sampled=sampled,truncated=truncated,resolved_values=sorted(v for v in counts if v),
        value_counts=dict(counts),resolution_counts=dict(uses),values={})
    return info


def clean_boundary_roundoff(records,crs,metric,cancelled=None):
    """Normalize touching/numerically adjacent boundaries with a micrometre gap.

    Meaningful overlaps remain unchanged for the normal conflict report. No
    tolerance is added to the shared parcel conflict checker.
    """
    source_crs=CRS.from_user_input(crs)
    unit_tolerance=1e-11 if source_crs.is_geographic else 1e-6/source_crs.axis_info[0].unit_conversion_factor
    to_metric=Transformer.from_crs(source_crs,metric,always_xy=True).transform
    geometries=[shape(r['geometry']) for r in records];tree=STRtree(geometries)
    adjustments=[];changed=set()
    for j in range(len(geometries)):
        checkpoint(cancelled)
        masks=[];pairs=[]
        for i in sorted(map(int,tree.query(geometries[j].buffer(unit_tolerance),predicate='intersects'))):
            if i>=j:continue
            overlap=geometries[i].intersection(geometries[j])
            if overlap.area>0:
                if not overlap.buffer(-unit_tolerance).is_empty:continue
                area=transform(to_metric,overlap).area
                if area<=0:
                    factor=111320.**2 if source_crs.is_geographic else source_crs.axis_info[0].unit_conversion_factor**2
                    area=overlap.area*factor
                if area>.0001:continue
            elif geometries[i].distance(geometries[j])<=unit_tolerance:
                area=0.
            else:continue
            masks.append(geometries[i])
            pairs.append(dict(parcel_id_a=records[i]['properties']['parcel_id'],
                parcel_id_b=records[j]['properties']['parcel_id'],overlap_m2=area))
        if masks:
            trimmed=polygon_part(geometries[j].difference(unary_union(masks).buffer(unit_tolerance)))
            if trimmed.is_empty or not trimmed.is_valid:continue
            geometries[j]=trimmed;changed.add(j)
            adjustments.extend(pairs)
    for index in changed:
        records[index]['geometry']=mapping(geometries[index])
        area,rect,aspect=shape_metrics(transform(to_metric,geometries[index]))
        records[index]['properties'].update(area_m2=area,rect=rect,aspect=aspect)
    return dict(adjusted_pairs=len(adjustments),changed_parcels=len(changed),
        tolerance_m=1e-6,maximum_overlap_m2=.0001,includes_touching_boundaries=True,adjustments=adjustments)


def import_forest_gis(gis,classification,classes,out,species_field=None,analysis_field=None,class_mapping=None,
        layer=None,image=None,source_name='森林GIS（樹種ポリゴン）',source_year='',source_url='',
        max_parcels=50000,cancelled=None,progress=None):
    checkpoint(cancelled)
    schema=forest_schema(gis,layer,species_field,analysis_field,require_fields=True)
    forest=dict(species_field=schema['preferred'],analysis_field=schema['analysis_preferred'],
        resolution_order='species_then_analysis_per_polygon',
        resolution_counts=dict(species=0,analysis=0,unresolved=0),
        unknown_values=sorted(UNKNOWN),unlisted_valid_species='same_name_class',
        note='Species IDs are not interpreted as names. Other N/L and species-group names are retained as supplied.')
    def resolve(attributes):
        value,field,kind=choose_species(attributes,schema['preferred'],schema['analysis_preferred'])
        forest['resolution_counts'][kind]+=1
        return value,field
    out=Path(out)
    if out.exists():raise ValueError('Choose a new output folder.')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.forest_gis_',dir=out.parent) as scratch:
        prepared=Path(scratch)/'prepared'
        info=import_public_gis(gis,classification,classes,prepared,layer=schema['layer'],image=image,
            class_mapping=class_mapping,source_name=source_name,source_year=source_year,source_url=source_url,
            max_parcels=max_parcels,cancelled=cancelled,progress=progress,category_resolver=resolve,
            identity_mapping=True,candidate_stem='forest_candidates',extra_metadata=dict(forest_gis=forest))
        path=prepared/'forest_candidates.gpkg';records,crs,record_schema=read_parcels(path)
        with rasterio.open(classification) as src:
            metric,*_=local_metric_geometry(src,Window(0,0,src.width,src.height))
        (progress or (lambda text:print(text,flush=True)))('森林GISの微小な境界誤差を確認しています…')
        report=clean_boundary_roundoff(records,crs,metric,cancelled)
        if report['adjusted_pairs']:
            write_parcels(path,records,crs,record_schema,allow_overwrite=True)
        info['forest_gis']['boundary_roundoff']={k:v for k,v in report.items() if k!='adjustments'}
        info['forest_gis']['boundary_roundoff']['report_file']=str((out/'forest_boundary_adjustments.json').resolve())
        (prepared/'forest_boundary_adjustments.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        (prepared/'SOURCE_DATA.txt').write_text(f'出典：{source_name}\nデータ年度：{source_year or "未指定"}\n参照URL：{source_url}\n'
            f'元GPKG：{Path(gis).resolve()}\nレイヤー：{schema["layer"]}\n'
            f'加工：対象範囲で切り取り、{schema["preferred"]} → {schema["analysis_preferred"]} の順で区画ごとに樹種を選択。'
            f'未判明は未割り当て。接する境界等を約1µm補正（{report["adjusted_pairs"]}組）。全区画は未採用です。\n',encoding='utf8')
        for target in (metadata_path(path),prepared/'forest_info.json'):
            target.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
        checkpoint(cancelled)
        if out.exists():raise ValueError('Output appeared during import. Choose a new folder.')
        prepared.rename(out)
    return info


def merge_forest(classification,classes,candidates,out,forest_name='森林',raster_format='tif',vector_format='gpkg'):
    if not load_metadata(candidates).get('forest_gis'):
        raise ValueError('Select reviewed forest candidates and their .paddy.json metadata.')
    from paddy_merge import merge_paddy
    report=merge_paddy(classification,classes,candidates,out,paddy_name=forest_name,
        raster_format=raster_format,vector_format=vector_format,output_stem='vegetation_with_forest')
    (Path(out)/'forest_merge_info.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation',choices=('import','merge'),default='merge')
    for key in ('classification','classes','out'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('gis','candidates','image','mapping-json'):
        p.add_argument('--'+key,type=Path)
    for key in ('layer','species-field','analysis-field'):
        p.add_argument('--'+key)
    p.add_argument('--forest-name',default='森林')
    p.add_argument('--source-name',default='森林GIS（樹種ポリゴン）')
    p.add_argument('--source-year',default='');p.add_argument('--source-url',default='')
    p.add_argument('--raster-format',choices=('tif','png'),default='tif')
    p.add_argument('--vector-format',choices=('gpkg','geojson','shp'),default='gpkg')
    a=p.parse_args()
    if a.operation=='import':
        if not a.gis:p.error('--gis is required for import')
        mapping=json.loads(a.mapping_json.read_text('utf-8-sig')) if a.mapping_json else None
        import_forest_gis(a.gis,a.classification,a.classes,a.out,a.species_field,a.analysis_field,mapping,
            a.layer,a.image,a.source_name,a.source_year,a.source_url)
    else:
        if not a.candidates:p.error('--candidates is required for merge')
        merge_forest(a.classification,a.classes,a.candidates,a.out,a.forest_name,a.raster_format,a.vector_format)


if __name__=='__main__':main()
