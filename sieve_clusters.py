"""Remove small classified regions by area, without retraining the classifier."""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import rasterio
from rasterio.features import sieve
from rasterio.warp import transform


def pixel_area_info(src):
    if src.crs is None:
        raise ValueError("Input classification has no CRS; square metre thresholds require a CRS.")
    affine = src.transform
    if src.crs.is_projected and src.crs != rasterio.crs.CRS.from_epsg(3857):
        factor = src.crs.linear_units_factor[1]
        area = abs(affine.a*affine.e-affine.b*affine.d)*factor**2
        info = {"method": "projected_grid_area", "area_crs": src.crs.to_string(),
                "note": "Horizontal projected grid area; not sloped ground-surface area."}
    else:
        # A constant pixel-count sieve cannot implement latitude-dependent areas.
        # Estimate area at the crop centre in a local metric CRS, explicitly record it.
        col, row = src.width/2, src.height/2
        corners = [(col, row), (col+1, row), (col+1, row+1), (col, row+1)]
        xs = [affine.a*c+affine.b*r+affine.c for c, r in corners]
        ys = [affine.d*c+affine.e*r+affine.f for c, r in corners]
        lon, lat = transform(src.crs, "EPSG:4326", [xs[0]], [ys[0]])
        if not -80 <= lat[0] <= 84:
            raise ValueError("Reproject classification to a suitable local metric CRS before area sieving.")
        zone = min(60, max(1, int((lon[0]+180)//6)+1))
        crs = f"EPSG:{(32600 if lat[0]>=0 else 32700)+zone}"
        xx, yy = transform(src.crs, crs, xs, ys)
        x, y = np.array(xx)-xx[0], np.array(yy)-yy[0]
        area = abs(float(np.dot(x, np.roll(y, -1))-np.dot(y, np.roll(x, -1))))/2
        info = {"method": "local_utm_estimate_at_raster_centre", "area_crs": crs,
                "note": "One representative pixel area for the whole raster. Reproject large geographic/Web Mercator rasters for area accuracy."}
    if not math.isfinite(area) or area <= 0:
        raise ValueError("Cannot determine positive pixel area in square metres.")
    return dict(info, pixel_area_m2=area)


def sieve_classification(input_path, out_dir, area_m2, connectivity=8):
    if not isinstance(area_m2, int) or area_m2 < 1:
        raise ValueError("Minimum area must be a positive whole number of square metres.")
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    out = Path(out_dir)
    output_paths = [out/name for name in ("clusters_sieved.tif", "sieve_changes.tif", "sieve_counts.csv", "sieve_info.json")]
    if any(path.exists() for path in output_paths):
        raise ValueError("Sieve outputs already exist; use a new output directory.")
    with rasterio.open(input_path) as src:
        if src.count != 1 or src.dtypes[0] != "uint8" or src.nodata != 0:
            raise ValueError("Expected a single-band uint8 classification with NoData=0 (clusters.tif).")
        area_info = pixel_area_info(src)
        ratio = area_m2/area_info["pixel_area_m2"]
        threshold = max(1, math.ceil(ratio-1e-9*max(1, ratio)))
        # A larger threshold has identical semantics: no neighbour can be large enough.
        effective_threshold = min(threshold, src.width*src.height)
        if effective_threshold > 2147483647:
            raise ValueError("Pixel threshold exceeds GDAL's integer limit; reproject/resample the classification.")
        out.mkdir(parents=True, exist_ok=True)
        info = {"complete": False, "input": str(Path(input_path).resolve()), "minimum_area_m2": area_m2,
                "threshold_rule": "replace connected regions strictly smaller than minimum_area_m2",
                "minimum_pixels_to_keep": threshold, "gdal_threshold_pixels": effective_threshold,
                "connectivity": connectivity, **area_info,
                "algorithm": "GDAL sieve via Rasterio; merge into largest adjacent eligible region",
                "note": "Regions without a sufficiently large neighbour may remain. NoData is excluded and preserved.",
                "output": "clusters_sieved.tif", "change_map": "sieve_changes.tif"}
        report = out/"sieve_info.json"
        report.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        profile = src.profile.copy()
        profile.update(driver="GTiff", compress="deflate", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        start = time.perf_counter()
        before, after = np.zeros(256, np.int64), np.zeros(256, np.int64)
        changed = 0
        try:
            print(f"Sieve: {area_m2} m2 -> keep regions of at least {threshold:,} pixels; "
                  f"pixel area {area_info['pixel_area_m2']:.8g} m2; connectivity {connectivity}.", flush=True)
            if area_info["method"].startswith("local_utm"):
                print("Area is an estimate at raster centre; see sieve_info.json.", flush=True)
            print("Sieve: analysing connected regions over the full raster (3 GDAL passes). "
                  "Progress percentage is unavailable during this step.", flush=True)
            # Disk-backed output avoids allocating an entire uint8 output in the
            # Python heap. GDAL still needs memory proportional to region count.
            with tempfile.TemporaryDirectory(prefix=".sieve_work_", dir=out) as scratch:
                buffer = np.memmap(Path(scratch)/"sieve_uint8.bin", mode="w+", dtype="uint8", shape=(src.height, src.width))
                try:
                    sieve(rasterio.band(src, 1), size=effective_threshold, out=buffer,
                          mask=rasterio.band(src, 1), connectivity=connectivity)
                    print("Sieve: regions processed; saving outputs and counts...", flush=True)
                    with rasterio.open(output_paths[0], "w", **profile) as dst, \
                         rasterio.open(output_paths[1], "w", **dict(profile, nodata=255)) as changes:
                        try:
                            dst.write_colormap(1, src.colormap(1))
                        except ValueError:
                            pass
                        changes.write_colormap(1, {0: (180, 180, 180, 255), 1: (230, 40, 40, 255), 255: (0, 0, 0, 0)})
                        from runtime_utils import Progress
                        progress = Progress("Sieve save", math.ceil(src.width/512)*math.ceil(src.height/512))
                        for completed, (_, window) in enumerate(dst.block_windows(1), 1):
                            row, col = int(window.row_off), int(window.col_off)
                            h, w = int(window.height), int(window.width)
                            original = src.read(1, window=window)
                            valid = original != 0
                            clean = np.array(buffer[row:row+h, col:col+w])
                            clean[~valid] = 0
                            delta = valid & (original != clean)
                            dst.write(clean, 1, window=window)
                            changes.write(np.where(valid, delta.astype(np.uint8), 255), 1, window=window)
                            before += np.bincount(original[valid], minlength=256)
                            after += np.bincount(clean[valid], minlength=256)
                            changed += int(delta.sum())
                            progress.update(completed)
                        tags = src.tags()
                        tags.update(sieve_minimum_area_m2=str(area_m2), sieve_connectivity=str(connectivity))
                        dst.update_tags(**tags)
                        changes.update_tags(classes="0=unchanged; 1=changed; 255=NoData", source="clusters_sieved.tif vs original")
                finally:
                    buffer.flush()
                    buffer._mmap.close()
                    del buffer
            with output_paths[2].open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["cluster_id", "pixels_before", "pixels_after", "area_m2_before", "area_m2_after"])
                for code in np.where((before+after)>0)[0]:
                    writer.writerow([int(code), int(before[code]), int(after[code]),
                                     before[code]*area_info["pixel_area_m2"], after[code]*area_info["pixel_area_m2"]])
            info.update(complete=True, changed_pixels=changed, valid_pixels=int(before.sum()),
                        changed_area_m2=changed*area_info["pixel_area_m2"], elapsed_seconds=time.perf_counter()-start)
        finally:
            report.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Sieve complete: {changed:,} pixels changed; original classification preserved.", flush=True)
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classification", type=Path)
    parser.add_argument("--area-m2", type=int, required=True, help="Positive integer; minimum connected region area in m2")
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=8)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.area_m2 < 1:
        parser.error("--area-m2 must be a positive integer")
    if args.out.exists():
        parser.error("Output directory already exists; use a new --out")
    sieve_classification(args.classification, args.out, args.area_m2, args.connectivity)


if __name__ == "__main__":
    main()
