"""Map edited CSV class names to a semantic raster and connected-region polygons."""
import argparse
import colorsys
import csv
import json
import math
from pathlib import Path
import tempfile
import time

import fiona
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.shutil import copy as raster_copy
from rasterio.warp import transform_geom

from runtime_utils import Progress
from sieve_clusters import pixel_area_info


def read_names(path, name_column="class_name"):
    payload = Path(path).read_bytes()
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = payload.decode("cp932")
    import io
    reader = csv.DictReader(io.StringIO(text, newline=""))
    headers = [name.strip() for name in (reader.fieldnames or [])]
    if len(set(headers)) != len(headers) or "cluster_id" not in headers or name_column not in headers:
        raise ValueError(f"CSV must have unique headers including cluster_id and {name_column}")
    reader.fieldnames = headers
    names = {}
    for line, row in enumerate(reader, 2):
        if None in row:
            raise ValueError(f"CSV line {line}: extra columns; quote names that contain commas")
        if not any(str(v).strip() for v in row.values() if v is not None):
            continue
        try:
            value = (row["cluster_id"] or "").strip()
            cluster_id = int(value)
            if not 1 <= cluster_id <= 255 or cluster_id in names:
                raise ValueError()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"CSV line {line}: cluster_id must be unique and between 1 and 255") from exc
        names[cluster_id] = (row.get(name_column) or "").strip()
    return names


def build_mapping(names, counts, unlabeled="error"):
    used = [int(v) for v in np.flatnonzero(counts) if v != 0]
    missing = [code for code in used if not names.get(code)]
    if missing and unlabeled == "error":
        raise ValueError("Missing/blank class names for used cluster IDs: " + ",".join(map(str, missing)) +
                         ". Fill the CSV, or use --unlabeled keep/nodata explicitly.")
    lookup = np.zeros(256, np.uint8)
    classes, keys = [], {}
    for cluster_id in used:
        name = names.get(cluster_id, "")
        if not name:
            if unlabeled == "nodata":
                continue
            name = f"cluster_{cluster_id}"
            key = ("unlabeled", cluster_id)
        else:
            key = ("named", name)
        if key not in keys:
            class_id = len(classes)+1
            keys[key] = class_id
            classes.append(dict(class_id=class_id, class_name=name, cluster_ids=[], pixel_count=0))
        class_id = keys[key]
        lookup[cluster_id] = class_id
        item = classes[class_id-1]
        item["cluster_ids"].append(cluster_id)
        item["pixel_count"] += int(counts[cluster_id])
    if not classes:
        raise ValueError("No named/retained pixels remain for export")
    return lookup, classes, missing


def polygon_pixels(geometry, inverse):
    """Polygonized corners are integer grid coordinates; count cells including holes."""
    areas = []
    for ring in geometry["coordinates"]:
        xy = np.asarray(ring, dtype=np.float64)
        cols = np.rint(inverse.a*xy[:, 0]+inverse.b*xy[:, 1]+inverse.c)
        rows = np.rint(inverse.d*xy[:, 0]+inverse.e*xy[:, 1]+inverse.f)
        # Translate before the shoelace formula to avoid cancellation on large coordinates.
        cols, rows = cols-cols[0], rows-rows[0]
        areas.append(abs(float(np.dot(cols, np.roll(rows, -1))-np.dot(rows, np.roll(cols, -1))))/2)
    return int(round(areas[0]-sum(areas[1:])))


def export_classes(input_path, labels_path, out_dir, raster_format="tif", vector_format="geojson",
                   name_column="class_name", unlabeled="error"):
    if raster_format not in ("tif", "png") or vector_format not in ("geojson", "gpkg", "shp"):
        raise ValueError("Unsupported export format")
    if unlabeled not in ("error", "keep", "nodata"):
        raise ValueError("Invalid unlabeled policy")
    out = Path(out_dir)
    if out.exists():
        raise ValueError("Use a new output directory; existing exports will not be overwritten")
    names = read_names(labels_path, name_column)
    with rasterio.open(input_path) as src:
        if src.count != 1 or src.dtypes[0] != "uint8" or src.nodata != 0 or src.crs is None:
            raise ValueError("Expected a georeferenced single-band uint8 classification with NoData=0")
        started = time.perf_counter()
        counts = np.zeros(256, np.int64)
        blocks = math.ceil(src.width/src.block_shapes[0][1])*math.ceil(src.height/src.block_shapes[0][0])
        scan = Progress("Read cluster IDs", blocks)
        for completed, (_, window) in enumerate(src.block_windows(1), 1):
            data = src.read(1, window=window, masked=True)
            counts += np.bincount(data.compressed(), minlength=256)
            scan.update(completed)
        counts[0] = 0
        lookup, classes, missing = build_mapping(names, counts, unlabeled)
        if vector_format == "shp" and any(len(item["class_name"].encode("utf-8")) > 254 for item in classes):
            raise ValueError("SHP class names must fit in 254 UTF-8 bytes. Shorten names or select GPKG/GeoJSON.")
        area = pixel_area_info(src)
        try:
            original_palette = src.colormap(1)
        except ValueError:
            original_palette = {}
        palette = {0: (0, 0, 0, 0)}
        for item in classes:
            code = item["class_id"]
            color = original_palette.get(item["cluster_ids"][0])
            if color is None:
                color = tuple(round(255*v) for v in colorsys.hsv_to_rgb((code*.61803398875) % 1, .65, .9))+(255,)
            palette[code] = tuple(color[:3])+(255,)
            item["color_hex"] = "#" + "".join(f"{v:02X}" for v in color[:3])
        out.mkdir(parents=True)
        raster_path = out/f"classified.{raster_format}"
        vector_path = out/f"classified.{vector_format}"
        info = dict(complete=False, input=str(Path(input_path).resolve()), labels=str(Path(labels_path).resolve()),
                    raster_format=raster_format, vector_format=vector_format, unlabeled_policy=unlabeled,
                    missing_name_cluster_ids=missing, input_crs=src.crs.to_string(),
                    vector_crs="EPSG:4326" if vector_format == "geojson" else src.crs.to_string(),
                    raster=str(raster_path.name), vector=str(vector_path.name),
                    pixel_area=area, connectivity=4, classes=classes,
                    note="Identical trimmed names are merged before polygonization; disconnected regions remain separate features.")
        report = out/"export_info.json"
        report.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            # PNG has only CreateCopy support. A temporary tiled TIFF keeps relabeling
            # and polygonization blockwise even when PNG is selected for delivery.
            with tempfile.TemporaryDirectory(prefix=".export_work_", dir=out) as scratch:
                semantic = raster_path if raster_format == "tif" else Path(scratch)/"semantic.tif"
                profile = dict(driver="GTiff", width=src.width, height=src.height, count=1, dtype="uint8",
                               crs=src.crs, transform=src.transform, nodata=0, tiled=True, compress="deflate",
                               blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
                print(f"Relabel: {len(classes)} classes from {int((counts>0).sum())} clusters...", flush=True)
                progress = Progress("Relabel", blocks)
                with rasterio.open(semantic, "w", **profile) as dst:
                    dst.write_colormap(1, palette)
                    dst.set_band_description(1, "semantic_class_id")
                    for completed, (_, window) in enumerate(src.block_windows(1), 1):
                        data = src.read(1, window=window, masked=True)
                        dst.write(lookup[data.filled(0)], 1, window=window)
                        progress.update(completed)
                    dst.update_tags(class_names=json.dumps({str(c["class_id"]): c["class_name"] for c in classes}, ensure_ascii=False),
                                    description="Semantic classes mapped from edited class_labels.csv; 0=NoData")
                if raster_format == "png":
                    print("Writing paletted PNG and georeferencing sidecars...", flush=True)
                    raster_copy(semantic, raster_path, driver="PNG", ZLEVEL=6)
                    a = src.transform
                    world = [a.a, a.d, a.b, a.e, a.c+(a.a+a.b)/2, a.f+(a.d+a.e)/2]
                    raster_path.with_suffix(".pgw").write_text("\n".join(f"{v:.17g}" for v in world)+"\n", encoding="ascii")
                    raster_path.with_suffix(".prj").write_text(src.crs.to_wkt(), encoding="utf-8")
                schema = {"geometry": "Polygon", "properties": {"class_id": "int", "class_name": "str:254" if vector_format == "shp" else "str",
                                                                    "pixels": "int64", "area_m2": "float"}}
                driver = {"geojson": "GeoJSON", "gpkg": "GPKG", "shp": "ESRI Shapefile"}[vector_format]
                options = dict(driver=driver, schema=schema, encoding="UTF-8")
                if vector_format == "geojson":
                    options.update(crs="EPSG:4326", RFC7946="YES", COORDINATE_PRECISION=10)
                else:
                    options["crs_wkt"] = src.crs.to_wkt()
                if vector_format == "gpkg":
                    options["layer"] = "classified"
                polygon_count, pixel_total = 0, 0
                last_message = time.monotonic()
                by_class_pixels = np.zeros(256, np.int64)
                print("Polygonizing full raster (4-neighbour connectivity); complex rasters can take time...", flush=True)
                with rasterio.open(semantic) as named, fiona.open(vector_path, "w", **options) as vector:
                    inverse = ~named.transform
                    batch = []
                    for geometry, value in shapes(rasterio.band(named, 1), mask=rasterio.band(named, 1),
                                                  connectivity=4, transform=named.transform):
                        class_id = int(value)
                        pixels = polygon_pixels(geometry, inverse)
                        if pixels <= 0:
                            raise RuntimeError("Invalid polygon area encountered")
                        by_class_pixels[class_id] += pixels
                        item = classes[class_id-1]
                        if vector_format == "geojson":
                            geometry = transform_geom(named.crs, "EPSG:4326", geometry, precision=-1)
                        batch.append({"geometry": geometry, "properties": {
                            "class_id": class_id, "class_name": item["class_name"], "pixels": pixels,
                            "area_m2": pixels*area["pixel_area_m2"]}})
                        polygon_count += 1
                        pixel_total += pixels
                        if len(batch) >= 128:
                            vector.writerecords(batch)
                            batch.clear()
                        if polygon_count == 1 or time.monotonic()-last_message >= 5:
                            print(f"Polygons written/queued: {polygon_count:,}", flush=True)
                            last_message = time.monotonic()
                    if batch:
                        vector.writerecords(batch)
                for item in classes:
                    if int(by_class_pixels[item["class_id"]]) != item["pixel_count"]:
                        raise RuntimeError("Polygon pixel counts do not match the mapped raster")
                info.update(polygon_count=polygon_count, retained_pixels=pixel_total)
            with (out/"class_mapping.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["class_id", "class_name", "source_cluster_ids", "pixel_count", "area_m2", "color_hex"])
                for item in classes:
                    writer.writerow([item["class_id"], item["class_name"], ",".join(map(str, item["cluster_ids"])),
                                     item["pixel_count"], item["pixel_count"]*area["pixel_area_m2"], item["color_hex"]])
            info.update(complete=True, elapsed_seconds=time.perf_counter()-started)
        finally:
            info["files"] = [p.name for p in out.iterdir() if p.is_file()]
            report.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Export complete: {raster_path.name}, {vector_path.name}; {info['polygon_count']:,} polygons.", flush=True)
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classification", type=Path, help="clusters.tif or clusters_sieved.tif")
    parser.add_argument("--labels", type=Path, required=True, help="Edited class_labels.csv")
    parser.add_argument("--raster-format", choices=["tif", "png"], default="tif")
    parser.add_argument("--vector-format", choices=["geojson", "gpkg", "shp"], default="geojson")
    parser.add_argument("--name-column", default="class_name")
    parser.add_argument("--unlabeled", choices=["error", "keep", "nodata"], default="error")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    export_classes(args.classification, args.labels, args.out, args.raster_format,
                   args.vector_format, args.name_column, args.unlabeled)


if __name__ == "__main__":
    main()
