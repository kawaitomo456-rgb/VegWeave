"""Prepare local public parcel GIS for human review; never adopt automatically."""
import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import re
import tempfile

import fiona
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds,transform_geom
from rasterio.windows import Window
from shapely.geometry import Polygon,shape,mapping
from shapely.ops import unary_union

from feature_engine import local_metric_geometry
from paddy_candidates import shape_metrics
from paddy_common import PROPERTIES,metadata_path,source_signature,validate_geometry,write_parcels
from supervised_core import read_classes


class ImportCancelled(Exception):
    pass


def checkpoint(cancelled):
    if cancelled and cancelled():
        raise ImportCancelled("Import cancelled.")


def category_key(value):
    if value is None:
        return ""
    if isinstance(value,(float,np.floating)):
        if not math.isfinite(value):
            return ""
        return str(int(value)) if float(value).is_integer() else str(value)
    text=str(value).strip()
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?",text):
        return str(int(text.split(".")[0]))
    return text


def suggested_class(value):
    return {"100":"水田","田":"水田","水田":"水田","200":"畑","畑":"畑"}.get(category_key(value),"")


def footprint(src):
    return Polygon([src.transform*p for p in ((0,0),(src.width,0),(src.width,src.height),(0,src.height))])


def public_features(vector,src):
    if not vector.crs:
        raise ValueError("Public GIS needs a defined CRS. Assign the correct CRS in GIS before use.")
    bbox=transform_bounds(src.crs,vector.crs,*src.bounds,densify_pts=21)
    return vector.filter(bbox=bbox)


def inspect_public_gis(path,layer=None,classification=None,limit=2000,cancelled=None,progress=None):
    checkpoint(cancelled)
    layers=fiona.listlayers(path)
    selected=layer or layers[0]
    with ExitStack() as stack:
        vector=stack.enter_context(fiona.open(path,layer=selected))
        src=stack.enter_context(rasterio.open(classification)) if classification else None
        if src and not src.crs:
            raise ValueError("Base vegetation map needs a CRS.")
        iterator=public_features(vector,src) if src else iter(vector)
        fields=list(vector.schema["properties"])
        values={key:set() for key in fields}
        sampled=0
        for feature in iterator:
            checkpoint(cancelled)
            for key in fields:
                if len(values[key])<100:
                    values[key].add(category_key(feature["properties"].get(key)))
            sampled+=1
            if sampled>=limit:
                break
        preferred=next((key for key in ("land_type","耕地の種類","地目") if key in fields),"")
        return dict(layers=layers,layer=selected,fields=fields,sampled=sampled,preferred=preferred,
            values={key:sorted(items) for key,items in values.items()})


def polygon_part(geom):
    if geom.geom_type=="GeometryCollection":
        parts=[part for part in geom.geoms if part.geom_type in ("Polygon","MultiPolygon")]
        return unary_union(parts)
    return geom


def create_preview(src,image,folder,classes):
    factor=min(1.,1600/max(src.width,src.height))
    width,height=max(1,round(src.width*factor)),max(1,round(src.height*factor))
    affine=src.transform*rasterio.Affine.scale(src.width/width,src.height/height)
    if image:
        with rasterio.open(image) as photo:
            if not photo.crs or photo.count<3:
                raise ValueError("Preview orthophoto needs a CRS and at least three RGB bands.")
            with WarpedVRT(photo,crs=src.crs,transform=affine,width=width,height=height,
                    dtype="float32",resampling=Resampling.bilinear,nodata=float("nan")) as vrt:
                raw=vrt.read([1,2,3],masked=True)
                if not (~np.ma.getmaskarray(raw).any(axis=0)&np.isfinite(raw.data).all(axis=0)).any():
                    raise ValueError("Preview orthophoto has no valid overlap with the vegetation map.")
                dtype=np.dtype(photo.dtypes[0])
                scale=float(np.iinfo(dtype).max) if dtype.kind in "ui" else 1.
                rgb=np.clip(np.moveaxis(np.nan_to_num(raw.filled(0)),0,-1)/scale*255,0,255).astype("uint8")
        background="orthophoto"
    else:
        labels=src.read(1,out_shape=(height,width),resampling=Resampling.nearest)
        colors=np.full((256,3),128,"uint8");colors[0]=0
        try:
            for code,color in src.colormap(1).items():
                colors[code]=color[:3]
        except ValueError:
            pass
        for code,item in classes.items():
            color=item.get("color_hex","").lstrip("#")
            if len(color)==6:
                try:
                    colors[code]=[int(color[i:i+2],16) for i in (0,2,4)]
                except ValueError:
                    pass
        rgb=colors[labels]
        background="classification"
    Image.fromarray(rgb).save(folder/"preview.png")
    return dict(preview="preview.png",preview_transform=list(affine),background_kind=background)


def import_public_gis(gis,classification,classes,out,class_field="",class_mapping=None,layer=None,image=None,
        source_name="公共GIS",source_year="",source_url="",max_parcels=50000,cancelled=None,progress=None,
        category_resolver=None,identity_mapping=False,candidate_stem="paddy_candidates",extra_metadata=None):
    out=Path(out)
    if out.exists():
        raise ValueError("Use a new output directory. Original GIS and vegetation data are preserved.")
    if not 1<=max_parcels<=50000:
        raise ValueError("Parcel count limit must be between 1 and 50,000.")
    if not source_name.strip():
        raise ValueError("Enter the source data name.")
    if candidate_stem not in ('paddy_candidates','forest_candidates'):
        raise ValueError('Unsupported candidate output name.')
    assignments={}
    for key,value in (class_mapping or {}).items():
        canonical=category_key(key)
        name=str(value or "").strip()
        if canonical in assignments and assignments[canonical]!=name:
            raise ValueError(f"Duplicate category mapping: {key}")
        assignments[canonical]=name
    names=read_classes(classes)
    notify=progress or (lambda message:print(message,flush=True))
    records=[];unmapped={};clipped=0;nonpolygon=0
    checkpoint(cancelled)
    with rasterio.open(classification) as src,fiona.open(gis,**({"layer":layer} if layer else {})) as vector:
        if src.count!=1 or src.dtypes[0]!="uint8" or src.nodata!=0 or not src.crs:
            raise ValueError("Use a semantic uint8 vegetation map with CRS and NoData=0.")
        if class_field and class_field not in vector.schema["properties"]:
            raise ValueError(f"Category field not found: {class_field}")
        metric,_,_,_=local_metric_geometry(src,Window(0,0,src.width,src.height))
        boundary=footprint(src)
        notify("公共GISから植生図の範囲に重なる区画を読み込んでいます…")
        scanned=0
        for feature in public_features(vector,src):
            checkpoint(cancelled)
            scanned+=1
            if not feature["geometry"] or feature["geometry"]["type"] not in ("Polygon","MultiPolygon"):
                nonpolygon+=1
                continue
            geom=validate_geometry(feature["geometry"])
            geom=shape(transform_geom(vector.crs,src.crs,mapping(geom)))
            cut=polygon_part(geom.intersection(boundary))
            if cut.is_empty or cut.area<=0:
                continue
            cut=validate_geometry(mapping(cut))
            if len(records)>=max_parcels:
                raise ValueError(f"More than {max_parcels:,} public parcels overlap the base map. Split the area; existing GIS parcels are never thinned.")
            is_clipped=not cut.equals(geom)
            clipped+=int(is_clipped)
            attributes=dict(feature["properties"])
            value,used_field=(category_resolver(attributes) if category_resolver else
                (category_key(attributes.get(class_field)) if class_field else "",class_field))
            target=assignments.get(value,value if identity_mapping and value else "")
            if not target:
                unmapped[value]=unmapped.get(value,0)+1
            area,rect,aspect=shape_metrics(shape(transform_geom(src.crs,metric,mapping(cut))))
            props={key:None for key in PROPERTIES}
            props.update(parcel_id=len(records)+1,review=0,target_class=target,candidate=int(bool(target)),
                area_m2=area,rect=rect,aspect=aspect,edge_cut=1 if is_clipped else None,
                main_name="",class_mix="",source_type=f"{used_field}={value}" if used_field else "",
                reason="公共GISの属性からクラス名を提案（未採用）" if target else "公共GISの区分が未割り当てです",
                note="植生図の外縁で区画を切り取りました" if is_clipped else "",
                source_id=str(next((attributes[k] for k in ("polygon_uuid","polygon_id","id") if attributes.get(k) is not None),feature.id)),
                source_attr=json.dumps(attributes,ensure_ascii=False,default=str))
            records.append(dict(geometry=mapping(cut),properties=props))
            if len(records)%250==0:
                notify(f"公共GIS: {len(records):,} 区画を準備しました")
        if not records:
            raise ValueError("No public GIS polygons overlap the vegetation map. Check the selected file, layer and CRS.")
        checkpoint(cancelled)
        public=dict(source_name=source_name.strip(),source_year=str(source_year).strip(),source_url=source_url.strip(),
            source_file=str(Path(gis).resolve()),layer=vector.name,class_field=class_field,mapping=assignments,
            imported_at=datetime.now(timezone.utc).isoformat(),clipped_parcels=clipped,unmapped_values=unmapped,
            skipped_nonpolygon=nonpolygon,scanned_features=scanned,
            processing="Reprojected and clipped to the base map footprint; target classes proposed from attributes. All decisions initially unreviewed.")
        info=dict(complete=True,classification=source_signature(classification,src),classes=str(Path(classes).resolve()),
            image=str(Path(image).resolve()) if image else None,crs=src.crs.to_string(),method="public GIS attribute import",
            count=len(records),suggested=sum(r["properties"]["candidate"] for r in records),public_gis=public,
            note="Source categories describe the public dataset, not guaranteed current crop/land cover. RGB/terrain features, base class fractions and internal NoData contact are not measured.")
        if extra_metadata:
            info.update(extra_metadata)
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".public_gis_",dir=out.parent) as scratch:
            prepared=Path(scratch)/"prepared";prepared.mkdir()
            notify("確認用の背景画像を作成しています…")
            info.update(create_preview(src,image,prepared,names))
            checkpoint(cancelled)
            target=prepared/(candidate_stem+".gpkg")
            write_parcels(target,records,src.crs)
            metadata_path(target).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
            (prepared/("forest_info.json" if candidate_stem=='forest_candidates' else "paddy_info.json")).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
            checkpoint(cancelled)
            if out.exists():
                raise ValueError("Output directory appeared during import. Choose a new directory.")
            prepared.rename(out)
    notify(f"公共GIS: {len(records):,} 区画を取り込みました。全区画が未確認です。")
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("gis","classification","classes","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--class-field",default="")
    parser.add_argument("--mapping-json",type=Path,help="JSON object mapping source category values to proposed class names.")
    parser.add_argument("--layer")
    parser.add_argument("--image",type=Path)
    parser.add_argument("--source-name",default="公共GIS")
    parser.add_argument("--source-year",default="")
    parser.add_argument("--source-url",default="")
    parser.add_argument("--max-parcels",type=int,default=50000)
    values=vars(parser.parse_args())
    path=values.pop("mapping_json")
    values["class_mapping"]=json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    import_public_gis(**values)


if __name__=="__main__":
    main()
