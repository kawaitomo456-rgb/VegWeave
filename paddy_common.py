"""Shared, lossless parcel review records and source-grid identity checks."""
import json
import math
from pathlib import Path
import uuid

import fiona
import rasterio
from shapely.geometry import shape, mapping

PROPERTIES = {"parcel_id":"int", "review":"int", "target_class":"str", "candidate":"int", "score":"float",
    "area_m2":"float", "rect":"float", "aspect":"float", "green_frac":"float",
    "row_dir":"float", "farm_ctx":"float", "edge_cut":"int", "main_id":"int",
    "main_name":"str", "class_mix":"str", "reason":"str", "note":"str", "source_id":"str", "source_attr":"str", "source_type":"str"}


def metadata_path(path):
    return Path(path).with_suffix(".paddy.json")


def source_signature(path, src):
    stat = Path(path).stat()
    return dict(path=str(Path(path).resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
        width=src.width, height=src.height, crs=src.crs.to_string(), transform=list(src.transform))


def validate_geometry(geometry):
    geom = shape(geometry)
    if (geom.geom_type not in ("Polygon","MultiPolygon") or geom.is_empty or not geom.is_valid
            or not all(math.isfinite(v) for v in geom.bounds)):
        raise ValueError("Parcel geometry must be a valid, nonempty Polygon/MultiPolygon. Repair it in GIS before use.")
    return geom


def read_parcels(path, layer="parcels", max_records=50000):
    rows=[]
    seen=set()
    with fiona.open(path, **({"layer":layer} if layer else {})) as src:
        crs=src.crs_wkt or src.crs
        if not crs or not {"parcel_id","review"} <= set(src.schema["properties"]):
            raise ValueError("Review data needs a CRS and parcel_id/review fields.")
        schema=dict(src.schema)
        schema["properties"]=dict(src.schema["properties"])
        schema["properties"].setdefault("note","str")
        schema["properties"].setdefault("target_class","str")
        schema["properties"].setdefault("source_type","str")
        for feature in src:
            if len(rows)>=max_records:
                raise ValueError(f"Too many review records; limit is {max_records:,}. Use a smaller analysis area.")
            props=dict(feature["properties"])
            props.setdefault("note","")
            props["target_class"]=(props.get("target_class") or "").strip()
            props["source_type"]=props.get("source_type") or ""
            code, status=props["parcel_id"],props["review"]
            if (not isinstance(code,int) or code<1 or code in seen or not isinstance(status,int) or status not in (0,1,2)):
                raise ValueError("parcel_id must be a unique positive integer; review must be 0=unreviewed, 1=accept, 2=reject.")
            seen.add(code)
            geom=validate_geometry(feature["geometry"])
            rows.append(dict(geometry=mapping(geom),properties=props))
    return rows,crs,schema


def write_parcels(path, records, crs, schema=None, allow_overwrite=False):
    target=Path(path)
    if target.exists() and not allow_overwrite:
        raise ValueError("Parcel output already exists. Choose a new filename.")
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(f".{target.stem}_{uuid.uuid4().hex}.gpkg")
    schema=schema or dict(geometry="Unknown",properties=PROPERTIES)
    try:
        with fiona.open(temporary,"w",driver="GPKG",layer="parcels",crs_wkt=rasterio.crs.CRS.from_user_input(crs).to_wkt(),
                schema=schema,encoding="UTF-8") as dst:
            dst.writerecords(records)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_metadata(path):
    sidecar=metadata_path(path)
    return json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}


def save_review(source, target, records, crs, schema):
    # Preserve geometry and source attributes, including per-parcel target classes.
    write_parcels(target,records,crs,schema,allow_overwrite=True)
    info=load_metadata(source)
    if info:
        if info.get("preview"):
            preview=Path(info["preview"])
            if not preview.is_absolute():
                preview=Path(source).parent/preview
            try:
                info["preview"]=str(preview.resolve().relative_to(Path(target).parent.resolve()))
            except ValueError:
                info["preview"]=str(preview.resolve())
        info["review_source"]=str(Path(source).resolve())
        metadata_path(target).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
