"""Stream conflicting adopted parcel pairs to CSV and a spatial GeoPackage."""
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path

import fiona
import rasterio
from rasterio.warp import transform_geom
from shapely.geometry import shape,mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree


FIELDS={"conflict_id":"int","parcel_id_a":"int","class_name_a":"str","source_id_a":"str",
    "parcel_id_b":"int","class_name_b":"str","source_id_b":"str","overlap_m2":"float"}
HEADERS=("競合ID","区画ID_A","クラス名_A","元区画ID_A","区画ID_B","クラス名_B","元区画ID_B","重複面積_m2")


def polygon_parts(geom):
    if geom.geom_type=="Polygon":
        yield geom
    elif hasattr(geom,"geoms"):
        for part in geom.geoms:
            yield from polygon_parts(part)


def write_conflict_report(accepted,parcel_crs,metric_crs,out,classification=None,candidates=None,max_pairs=100000):
    """Create output only upon the first conflict. Boundary-only touches are allowed.

    Areas are geometric, measured in a local metre-based CRS; they are independent
    of raster resolution and NoData. Pairwise areas may count triple overlaps twice.
    """
    if max_pairs<1:
        raise ValueError("Conflict report limit must be positive.")
    out=Path(out)
    geometries=[shape(record["geometry"]) for record in accepted]
    tree=STRtree(geometries)
    count=0;truncated=False;area_sum=0.;participants={}
    paths={"csv":"parcel_conflicts.csv","gpkg":"parcel_conflicts.gpkg"}
    samples=[]
    with ExitStack() as stack:
        writer=vector=None
        for i,geom in enumerate(geometries):
            for j in sorted(map(int,tree.query(geom,predicate="intersects"))):
                first,second=accepted[i]["properties"],accepted[j]["properties"]
                if j<=i or first["target_class"]==second["target_class"]:
                    continue
                overlap=geom.intersection(geometries[j])
                if overlap.area<=0:
                    continue
                if count>=max_pairs:
                    truncated=True
                    break
                overlap=unary_union(list(polygon_parts(overlap)))
                metric=shape(transform_geom(parcel_crs,metric_crs,mapping(overlap)))
                area=float(metric.area)
                if not math.isfinite(area):
                    raise ValueError("Cannot measure overlap area in the local metric CRS. Check parcel coordinates.")
                if writer is None:
                    out.mkdir(parents=True,exist_ok=False)
                    stream=stack.enter_context((out/paths["csv"]).open("w",encoding="utf-8-sig",newline=""))
                    writer=csv.writer(stream)
                    writer.writerow(HEADERS)
                    vector=stack.enter_context(fiona.open(out/paths["gpkg"],"w",driver="GPKG",layer="overlaps",
                        schema=dict(geometry="Unknown",properties=FIELDS),encoding="UTF-8",
                        crs_wkt=rasterio.crs.CRS.from_user_input(parcel_crs).to_wkt()))
                if first["parcel_id"]>second["parcel_id"]:
                    first,second=second,first
                count+=1;area_sum+=area
                props=dict(conflict_id=count,parcel_id_a=first["parcel_id"],class_name_a=first["target_class"],source_id_a=first.get("source_id") or "",
                    parcel_id_b=second["parcel_id"],class_name_b=second["target_class"],source_id_b=second.get("source_id") or "",overlap_m2=area)
                writer.writerow([props[key] for key in FIELDS])
                vector.write(dict(geometry=mapping(overlap),properties=props))
                for item in (first,second):
                    participants[item["parcel_id"]]=participants.get(item["parcel_id"],0)+1
                if len(samples)<10:
                    samples.append(props)
                if count%1000==0:
                    print(f"Parcel conflicts: {count:,} pairs recorded...",flush=True)
            if truncated:
                break
    if not count:
        return None
    # A second layer provides entire parcels for locating/editing original boundaries.
    schema=dict(geometry="Unknown",properties={"parcel_id":"int","class_name":"str","source_id":"str","conflicts":"int"})
    with fiona.open(out/paths["gpkg"],"w",driver="GPKG",layer="parcels",schema=schema,encoding="UTF-8",
            crs_wkt=rasterio.crs.CRS.from_user_input(parcel_crs).to_wkt()) as dst:
        for record in accepted:
            props=record["properties"]
            code=props["parcel_id"]
            if code in participants:
                dst.write(dict(geometry=record["geometry"],properties=dict(parcel_id=code,class_name=props["target_class"],
                    source_id=props.get("source_id") or "",conflicts=participants[code])))
    info=dict(complete=False,status="conflicting_adopted_parcels",classification=str(Path(classification).resolve()) if classification else None,
        candidates=str(Path(candidates).resolve()) if candidates else None,reported_conflict_pairs=count,
        conflicting_parcels=len(participants),conflict_scan_complete=not truncated,report_limit=max_pairs,
        detected_pairs_at_least=count+int(truncated),pairwise_overlap_area_sum_m2=area_sum,
        area_crs=rasterio.crs.CRS.from_user_input(metric_crs).to_string(),
        area_method="Planar geometry area in a local metre-based CRS; pairwise sums can double-count multi-parcel overlaps.",
        includes_subpixel_overlaps=True,includes_nodata_and_outside_map_overlaps=True,
        files=paths,gpkg_layers={"overlaps":"Pairwise overlapping geometry","parcels":"Entire conflicting adopted parcels"},
        integration_started=False,original_files_preserved=True)
    (out/"paddy_merge_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"競合レポート: {count:,} 組 / {len(participants):,} 区画。植生図の統合は開始していません。",flush=True)
    for sample in samples:
        print(f"  ID {sample['parcel_id_a']} [{sample['class_name_a']}] <-> ID {sample['parcel_id_b']} [{sample['class_name_b']}]: {sample['overlap_m2']:.12g} m2",flush=True)
    print(f"CSV: {(out/paths['csv']).resolve()}\nGPKG: {(out/paths['gpkg']).resolve()}",flush=True)
    if truncated:
        print(f"競合の記録上限 {max_pairs:,} 組に達したため、一部の競合のみ出力しました。対象範囲を分割して確認してください。",flush=True)
    return info
