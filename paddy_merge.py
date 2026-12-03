"""Apply only explicitly accepted parcels to a NEW semantic vegetation map."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.shutil import copy as raster_copy
from rasterio.warp import transform_geom, transform_bounds
from rasterio.windows import bounds as window_bounds
from rasterio.windows import Window
from shapely.geometry import shape,mapping,box
from shapely.strtree import STRtree

from export_classes import polygon_pixels
from paddy_common import read_parcels, load_metadata, write_parcels
from runtime_utils import Progress
from sieve_clusters import pixel_area_info
from supervised_core import read_classes
from feature_engine import local_metric_geometry
from parcel_conflicts import write_conflict_report


def merge_paddy(classification,classes,candidates,out,paddy_name="水田",raster_format="tif",vector_format="gpkg",output_stem="vegetation_with_paddy"):
    if output_stem not in ("vegetation_with_paddy", "vegetation_with_transport", "vegetation_with_forest"):
        raise ValueError("Unsupported output name.")
    out=Path(out)
    if out.exists():
        raise ValueError("Use a new output directory; the base vegetation map is never overwritten.")
    paddy_name=paddy_name.strip()
    if not paddy_name or raster_format not in ("tif","png") or vector_format not in ("gpkg","geojson","shp"):
        raise ValueError("Choose a nonblank paddy class name and supported output formats.")
    records,parcel_crs,schema=read_parcels(candidates)
    accepted=[r for r in records if r["properties"]["review"]==1]
    if not accepted:
        raise ValueError("No adopted parcels. Review the candidates and set review=1 for parcels to apply.")
    names=read_classes(classes)
    original_ids=set(names)
    class_ids={}
    for code,item in sorted(names.items()):
        class_ids.setdefault(item["class_name"],code)
    free=sorted(set(range(1,256))-set(names))
    for record in accepted:
        name=record["properties"].get("target_class","").strip() or paddy_name
        record["properties"]["target_class"]=name
        if name not in class_ids:
            if not free:
                raise ValueError("No free uint8 class ID remains. Merge existing semantic classes first.")
            code=free.pop(0)
            class_ids[name]=code
            colors=("#49A85B","#C5A653","#B47635","#5F963F","#91B35A")
            names[code]=dict(class_name=name,color_hex=colors[(len(class_ids)-1)%len(colors)])
    applied_classes={name:class_ids[name] for name in dict.fromkeys(r["properties"]["target_class"] for r in accepted)}
    paddy_id=class_ids.get(paddy_name)
    if vector_format=="shp" and any(len(v["class_name"].encode("utf-8"))>254 for v in names.values()):
        raise ValueError("Class names exceed SHP limits. Use GPKG or GeoJSON.")
    metadata=load_metadata(candidates)
    transport=metadata.get("transport",{})
    if (transport.get("source")=="gsi" and
            transport.get("parameters",{}).get("road_surface_method")!="paired_road_edges"):
        raise ValueError("These XML candidates use the old enclosed-face method. Recreate XML candidates with v7.1 or later before integration.")
    with rasterio.open(classification) as src:
        if src.count!=1 or src.dtypes[0]!="uint8" or src.nodata!=0 or not src.crs:
            raise ValueError("Use a semantic uint8 classification with CRS and NoData=0.")
        signature=metadata.get("classification")
        if signature:
            if (src.width!=signature["width"] or src.height!=signature["height"]
                    or src.crs!=rasterio.crs.CRS.from_user_input(signature["crs"])
                    or not src.transform.almost_equals(rasterio.Affine(*signature["transform"][:6]),precision=1e-9)):
                raise ValueError("Base vegetation grid differs from the map used for candidate analysis.")
            if Path(classification).resolve()==Path(signature["path"]).resolve():
                stat=Path(classification).stat()
                if stat.st_size!=signature["size"] or stat.st_mtime_ns!=signature["mtime_ns"]:
                    raise ValueError("The base vegetation file changed after candidate analysis. Recreate candidates or use the original base map.")
        metric_crs,_,_,_=local_metric_geometry(src,Window(0,0,src.width,src.height))
        conflicts=write_conflict_report(accepted,parcel_crs,metric_crs,out,classification,candidates)
        if conflicts:
            suffix=" (partial report; split the area to inspect all conflicts)" if not conflicts["conflict_scan_complete"] else ""
            raise ValueError("Adopted parcels with different target classes overlap. "
                f"{conflicts['reported_conflict_pairs']:,} conflict pairs reported{suffix}. "
                "See parcel_conflicts.csv / parcel_conflicts.gpkg in the output folder.")
        area=pixel_area_info(src)
        try:
            palette=src.colormap(1)
        except ValueError:
            palette={0:(0,0,0,0)}
        for code,item in names.items():
            text=item.get("color_hex","").lstrip("#")
            if len(text)==6:
                try:
                    palette[code]=tuple(int(text[i:i+2],16) for i in (0,2,4))+(255,)
                except ValueError:
                    pass
            palette.setdefault(code,(100,160,100,255))
        out.mkdir(parents=True)
        report=dict(complete=False,classification=str(Path(classification).resolve()),candidates=str(Path(candidates).resolve()),
            accepted_parcels=len(accepted),paddy_class_id=paddy_id,paddy_class_name=paddy_name,
            applied_classes=applied_classes,
            existing_ids_preserved=True,nodata_preserved=True,pixel_area=area,
            raster_format=raster_format,vector_format=vector_format)
        if metadata.get("public_gis"):
            report["public_gis"]=metadata["public_gis"]
            public=metadata["public_gis"]
            attribution=(f"出典: {public['source_name']}\nデータ年度: {public.get('source_year') or '未指定'}\n"
                f"参照URL: {public.get('source_url','')}\n利用日時: {public.get('imported_at','')}\n"
                "加工内容: 公共GISの座標系変換・対象範囲での切り取りを行い、ユーザーが採用した区画を画像分類結果に反映しました。\n"
                "この出力は本アプリの利用者が編集・加工したデータです。出典機関が作成した植生図ではありません。\n")
            (out/"SOURCE_DATA.txt").write_text(attribution,encoding="utf-8")
        if metadata.get("transport"):
            report["transport"]=metadata["transport"]
            (out/"SOURCE_DATA.txt").write_text(metadata["transport"]["attribution"]+
                "\n加工内容：ユーザーが採用した道路・鉄道の候補を植生図に反映。元のNoDataを保持。\n",encoding="utf-8")
        if metadata.get('forest_gis'):
            report['forest_gis']=metadata['forest_gis']
            with (out/'SOURCE_DATA.txt').open('a',encoding='utf8') as provenance:
                provenance.write('森林GIS加工：区画ごとに樹種を優先し、未判明なら解析樹種を使用。接する境界等の約1µmの誤差補正は候補のforest_boundary_adjustments.jsonに記録。採用した区画のみを反映。\n')
        report_path=out/"paddy_merge_info.json"
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        counts=np.zeros(256,"int64")
        changed=applied=0
        profile=dict(driver="GTiff",width=src.width,height=src.height,count=1,dtype="uint8",nodata=0,
            crs=src.crs,transform=src.transform,tiled=True,blockxsize=512,blockysize=512,
            compress="deflate",BIGTIFF="IF_SAFER")
        try:
            with tempfile.TemporaryDirectory(prefix=".paddy_merge_",dir=out) as scratch:
                raster_path=out/f"{output_stem}.{raster_format}"
                semantic=raster_path if raster_format=="tif" else Path(scratch)/"semantic.tif"
                # Preserve adopted decisions; the index below serves block queries.
                accepted_path=out/"adopted_parcels.gpkg"
                write_parcels(accepted_path,accepted,parcel_crs,schema)
                # Dissolved transport networks can span the whole AOI. Index
                # once in memory and clip before projection/rasterization so a
                # large polygon is not reread and transformed for every block.
                apply_geometries=[shape(record['geometry']) for record in accepted]
                apply_tree=STRtree(apply_geometries)
                progress=Progress("Apply adopted parcels",sum(1 for _ in src.block_windows(1)))
                with rasterio.open(semantic,"w",**profile) as dst:
                    dst.write_colormap(1,palette)
                    dst.set_band_description(1,"semantic_class_id")
                    for done,(_,window) in enumerate(src.block_windows(1),1):
                        data=src.read(1,window=window,masked=True).filled(0)
                        unknown=set(map(int,np.unique(data)))-original_ids-{0}
                        if unknown:
                            raise ValueError(f"Base map contains IDs absent from class_mapping.csv: {sorted(unknown)}")
                        # Densified axis-aligned corner envelope also handles rotated source grids.
                        a=src.window_transform(window)
                        corners=[a*(x,y) for x,y in ((0,0),(window.width,0),(0,window.height),(window.width,window.height))]
                        xx,yy=zip(*corners)
                        query=transform_bounds(src.crs,parcel_crs,min(xx),min(yy),max(xx),max(yy),densify_pts=21)
                        query_box=box(*query)
                        geometries=[]
                        for index in sorted(map(int,apply_tree.query(query_box,predicate='intersects'))):
                            cut=apply_geometries[index].intersection(query_box)
                            if cut.area>0:
                                geometries.append((transform_geom(parcel_crs,src.crs,mapping(cut)),
                                    class_ids[accepted[index]['properties']['target_class']]))
                        labels=rasterize(geometries,out_shape=data.shape,transform=a,dtype="uint8",all_touched=False) if geometries else np.zeros(data.shape,"uint8")
                        selected=labels!=0
                        selected &= data!=0
                        applied+=int(selected.sum())
                        changed+=int((selected&(data!=labels)).sum())
                        data[selected]=labels[selected]
                        counts+=np.bincount(data.ravel(),minlength=256)
                        dst.write(data,1,window=window)
                        progress.update(done)
                    dst.update_tags(class_names=json.dumps({str(c):v["class_name"] for c,v in names.items()},ensure_ascii=False),
                        description="Original semantic IDs preserved; adopted parcels set to their target classes; NoData preserved.")
                if applied==0:
                    raise ValueError("Accepted parcels do not cover any valid base-map pixel. Check location, CRS and geometry.")
                if raster_format=="png":
                    raster_copy(semantic,raster_path,driver="PNG",ZLEVEL=6)
                    a=src.transform
                    raster_path.with_suffix(".pgw").write_text("\n".join(str(v) for v in [a.a,a.d,a.b,a.e,a.c+(a.a+a.b)/2,a.f+(a.d+a.e)/2])+"\n",encoding="ascii")
                    raster_path.with_suffix(".prj").write_text(src.crs.to_wkt(),encoding="utf-8")
                vector_path=out/f"{output_stem}.{vector_format}"
                schema_out=dict(geometry="Polygon",properties={"class_id":"int","class_name":"str:254" if vector_format=="shp" else "str","pixels":"int64","area_m2":"float"})
                options=dict(driver={"gpkg":"GPKG","geojson":"GeoJSON","shp":"ESRI Shapefile"}[vector_format],schema=schema_out,encoding="UTF-8")
                if vector_format=="geojson":
                    options.update(crs="EPSG:4326",RFC7946="YES",COORDINATE_PRECISION=10)
                else:
                    options["crs_wkt"]=src.crs.to_wkt()
                if vector_format=="gpkg":
                    options["layer"]=output_stem
                polygons=0
                with rasterio.open(semantic) as merged,fiona.open(vector_path,"w",**options) as vector:
                    batch=[]
                    for geometry,value in shapes(rasterio.band(merged,1),mask=rasterio.band(merged,1),transform=merged.transform,connectivity=4):
                        code=int(value)
                        pixels=polygon_pixels(geometry,~merged.transform)
                        if vector_format=="geojson":
                            geometry=transform_geom(merged.crs,"EPSG:4326",geometry)
                        batch.append(dict(geometry=geometry,properties=dict(class_id=code,class_name=names[code]["class_name"],pixels=pixels,area_m2=pixels*area["pixel_area_m2"])))
                        polygons+=1
                        if len(batch)>=128:
                            vector.writerecords(batch); batch.clear()
                            print(f"Integrated polygons: {polygons:,}",flush=True)
                    if batch:
                        vector.writerecords(batch)
                for filename,include_empty in (("class_mapping.csv",False),("class_mapping_all.csv",True)):
                    with (out/filename).open("w",encoding="utf-8-sig",newline="") as stream:
                        writer=csv.writer(stream)
                        writer.writerow(["class_id","class_name","pixel_count","grid_area_m2","color_hex"])
                        for code,item in sorted(names.items()):
                            if counts[code]==0 and not include_empty:
                                continue
                            color=palette[code]
                            writer.writerow([code,item["class_name"],int(counts[code]),int(counts[code])*area["pixel_area_m2"],"#"+"".join(f"{v:02X}" for v in color[:3])])
                report.update(complete=True,applied_pixels=applied,changed_pixels=changed,polygon_count=polygons,
                    raster=raster_path.name,vector=vector_path.name)
        finally:
            report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        subject={'vegetation_with_forest':'Forest','vegetation_with_transport':'Transport'}.get(output_stem,'Farmland')
        print(f"{subject} integration complete: {changed:,} pixels changed; {len(applied_classes)} assigned classes; original IDs and NoData preserved. {out}",flush=True)
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("classification","classes","candidates","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--paddy-name",default="水田")
    p.add_argument("--raster-format",choices=["tif","png"],default="tif")
    p.add_argument("--vector-format",choices=["gpkg","geojson","shp"],default="gpkg")
    merge_paddy(**vars(p.parse_args()))


if __name__=="__main__":
    main()
