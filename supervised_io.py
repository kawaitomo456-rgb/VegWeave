"""Feature recipe replay and aligned raster/vector teacher preparation."""
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import fiona
import numpy as np
import rasterio
from rasterio.features import geometry_window, rasterize
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform

from feature_engine import FeatureBuilder, NODATA
from gsi_dem import TileClient, prepare_dem
from runtime_utils import Progress


def region(src, bbox=None, aoi=None, layer=None):
    shapes = None
    if bbox:
        w, s, e, n = bbox
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError("Invalid WGS84 bbox: west south east north")
        xs, ys = np.linspace(w, e, 65), np.linspace(s, n, 65)
        ring = ([[float(x), s] for x in xs] + [[e, float(y)] for y in ys[1:]] +
                [[float(x), n] for x in xs[-2::-1]] + [[w, float(y)] for y in ys[-2::-1]])
        shapes = [transform_geom("EPSG:4326", src.crs, {"type": "Polygon", "coordinates": [ring]})]
    elif aoi:
        with fiona.open(aoi, **({"layer": layer} if layer else {})) as vector:
            crs = vector.crs_wkt or vector.crs
            if not crs:
                raise ValueError("AOI must have a CRS")
            shapes = []
            for item in vector:
                geom = item["geometry"]
                if geom is None:
                    continue
                if geom["type"] not in ("Polygon", "MultiPolygon"):
                    raise ValueError("AOI must contain polygons")
                shapes.append(transform_geom(crs, src.crs, geom))
        if not shapes:
            raise ValueError("AOI contains no polygons")
    return (geometry_window(src, shapes) if shapes else Window(0, 0, src.width, src.height)), shapes


def generate_features(image, recipe, out, bbox=None, aoi=None, layer=None,
                      cache_dir=None, cache_days=7, tile_limit=2000, terrain_max_cells=2000000, block_size=256, dsm=None):
    """Generate raw features with training recipe; never fit a new clusterer/scaler."""
    out = Path(out)
    args = SimpleNamespace(**dict(recipe))
    # Never replay the training image's DSM path for a different image.
    args.dsm = dsm
    if "dsm" in args.features and not dsm:
        raise ValueError("This feature recipe requires a --dsm GeoTIFF for the current image.")
    if dsm and "dsm" not in args.features:
        raise ValueError("This feature recipe does not use DSM; omit --dsm or use a DSM-trained recipe.")
    args.block_size = block_size
    args.terrain_max_cells = terrain_max_cells
    args.terrain_crs = recipe.get("terrain_crs")
    args.dem_source = recipe.get("dem_source", "DEM5A")
    with rasterio.open(image) as src, ExitStack() as resources:
        if not src.crs or max(args.bands) > src.count:
            raise ValueError("Input needs a CRS and the same RGB band arrangement as training")
        crop, shapes = region(src, bbox, aoi, layer)
        client, dem = None, None
        if set(args.features) & {"elevation", "terrain", "curvature"}:
            cache = Path(cache_dir) if cache_dir else out.parent/"gsi_tile_cache"
            client = TileClient(cache, tile_limit, cache_days, args.dem_source)
            prepare_dem(src, crop, shapes, args.bands, out, cache, tile_limit, cache_days, client=client)
            dem = resources.enter_context(rasterio.open(out/"dem.tif"))
        builder = FeatureBuilder(src, crop, shapes, args, out, resources, dem, client)
        if builder.names != recipe["feature_names"] or builder.groups != recipe["feature_groups"]:
            raise ValueError("Generated feature names/order differ from training recipe")
        width, height = int(crop.width), int(crop.height)
        profile = dict(driver="GTiff", width=width, height=height, count=len(builder.names), dtype="float32",
                       crs=src.crs, transform=window_transform(crop, src.transform), nodata=NODATA,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate", BIGTIFF="IF_SAFER")
        target = out/"features.tif"
        progress = Progress("New-image features", math.ceil(width/block_size)*math.ceil(height/block_size))
        with rasterio.open(target, "w", **profile) as dst:
            for index, name in enumerate(builder.names, 1):
                dst.set_band_description(index, name)
            for completed, (window, data, valid) in enumerate(builder.tiles(), 1):
                dst.write(np.moveaxis(np.where(np.isfinite(data), data, NODATA), -1, 0), window=window)
                progress.update(completed)
        return target, builder.metadata


def teacher_raster(labels, features, out, class_ids, layer=None, class_field="class_id"):
    labels = Path(labels)
    if labels.suffix.lower() not in (".gpkg", ".geojson", ".json", ".shp", ".kml"):
        with rasterio.open(labels) as src:
            if (src.count != 1 or src.crs != features.crs or src.width != features.width or src.height != features.height or
                    not src.transform.almost_equals(features.transform, precision=1e-9)):
                raise ValueError("Teacher raster must have exactly the same CRS, grid and extent as features.tif. "
                                 "Use the semantic classified.tif from the same run, or provide polygons.")
            if src.nodata not in (None, 0) or src.dtypes[0] != "uint8":
                raise ValueError("Teacher raster must be uint8; 0 is unlabelled/NoData")
        return labels
    target = Path(out)/"teacher_labels.tif"
    options = {"layer": layer} if layer else {}
    with fiona.open(labels, **options) as vector:
        crs = vector.crs_wkt or vector.crs
        if not crs or class_field not in vector.schema["properties"]:
            raise ValueError("Teacher polygons need a CRS and an integer class_id field")
        profile = features.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=0)
        total = math.ceil(features.width/512)*math.ceil(features.height/512)
        progress = Progress("Rasterize teacher polygons", total)
        with rasterio.open(target, "w", **dict(profile, blockxsize=512, blockysize=512)) as dst:
            for completed, (_, window) in enumerate(dst.block_windows(1), 1):
                # Densified transformed bounds keep vector filtering spatially indexed.
                a = window_transform(window, features.transform)
                cc, rr = (0, window.width, window.width, 0), (0, 0, window.height, window.height)
                xx = [a.a*c+a.b*r+a.c for c, r in zip(cc, rr)]
                yy = [a.d*c+a.e*r+a.f for c, r in zip(cc, rr)]
                bbox = (min(xx), min(yy), max(xx), max(yy))
                query = transform_bounds(features.crs, crs, *bbox, densify_pts=21)
                geometries = []
                for item in vector.filter(bbox=query):
                    if item["geometry"] is None:
                        continue
                    raw = item["properties"][class_field]
                    if raw is None or raw == "" or raw == 0:
                        continue
                    if isinstance(raw, str):
                        matches = [key for key, value in class_ids.items() if value["class_name"] == raw.strip()]
                        if len(matches) != 1:
                            raise ValueError(f"Polygon class name {raw!r} does not uniquely match class_mapping.csv")
                        code = matches[0]
                    else:
                        code = int(raw)
                        if code != raw or code not in class_ids:
                            raise ValueError(f"Polygon class ID {raw} is not in class_mapping.csv")
                    if item["geometry"]["type"] not in ("Polygon", "MultiPolygon"):
                        raise ValueError("Teacher vector must contain polygons")
                    geometries.append((transform_geom(crs, features.crs, item["geometry"]), code))
                shape = (int(window.height), int(window.width))
                data = rasterize(geometries, out_shape=shape, transform=window_transform(window, features.transform),
                                 fill=0, dtype="uint8", all_touched=False) if geometries else np.zeros(shape, np.uint8)
                dst.write(data, 1, window=window)
                progress.update(completed)
    return target
