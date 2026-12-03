"""Cluster an orthomosaic using selectable colour, spatial and terrain features."""
import argparse
import csv
import json
import math
from contextlib import ExitStack, nullcontext
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, help="Input GeoTIFF")
    region = p.add_mutually_exclusive_group()
    region.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                        help="Bounding box in WGS84 longitude/latitude")
    region.add_argument("--aoi", type=Path, help="Polygon SHP, GeoJSON, KML or GPKG")
    p.add_argument("--layer", help="Layer name for a multi-layer AOI")
    p.add_argument("--aoi-crs", help="Override missing/incorrect AOI CRS, e.g. EPSG:4326")
    p.add_argument("--bands", type=int, nargs=3, default=[1, 2, 3], metavar=("RED", "GREEN", "BLUE"))
    p.add_argument("--clusters", type=int, default=15)
    p.add_argument("--algorithm", choices=["kmeans", "gmm"], default="kmeans", help="Default: MiniBatchKMeans")
    p.add_argument("--gmm-covariance", choices=["diag", "full"], default="diag")
    p.add_argument("--gmm-n-init", type=int, default=3)
    p.add_argument("--gmm-max-iter", type=int, default=100)
    p.add_argument("--gmm-reg-covar", type=float, default=1e-6)
    p.add_argument("--gmm-probability", action="store_true", help="Write maximum component membership probability, not accuracy")
    p.add_argument("--k-search", type=int, nargs=2, metavar=("MIN", "MAX"),
                   help="Optionally compare every k in this inclusive range, e.g. 1 20")
    p.add_argument("--k-search-only", action="store_true", help="Write features and k comparison without full-image cluster raster")
    p.add_argument("--k-repeats", type=int, default=3, help="Random seeds per candidate k (default: 3)")
    p.add_argument("--silhouette-samples", type=int, default=2000, help="Fixed uniform subset for silhouette computation")
    p.add_argument("--k-plot-samples", type=int, default=3000, help="Fixed subset displayed in every PCA plot")
    p.add_argument("--samples", type=int, default=50000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--with-dem", action="store_true", help="Download selected GSI DEM tiles and use elevation")
    p.add_argument("--dem-source", type=str.upper, choices=["DEM1A", "DEM5A"], default="DEM5A",
                   help="DEM1A: prefer DEM1A then DEM5A; DEM5A: DEM5A only (default)")
    p.add_argument("--dem-only", action="store_true", help="Download DEM outputs without clustering")
    p.add_argument("--dem-weight", type=float, default=0.5, help="Elevation weight after standardization (default: 0.5)")
    p.add_argument("--cache-dir", type=Path, help="Shared PNG tile cache (default: output parent/gsi_tile_cache)")
    p.add_argument("--cache-days", type=float, default=7, help="Cache lifetime; 0 refreshes tiles")
    p.add_argument("--tile-limit", type=int, default=2000, help="Maximum unique tiles per run")
    p.add_argument("--features", help="Comma-separated: rgb,hsv,vegetation,texture,edge,elevation,terrain,curvature,dsm")
    p.add_argument("--dsm", type=Path, help="Optional single-band DSM GeoTIFF in metres; use with --features ...,dsm")
    p.add_argument("--group-weights", default="", help="Comma-separated overrides, e.g. rgb=1,texture=1,terrain=0.5")
    p.add_argument("--image-windows", type=float, nargs="+", default=[1, 3], help="Image neighbourhood widths in metres")
    p.add_argument("--terrain-windows", type=float, nargs="+", default=[15, 45], help="Relief/TPI widths in metres")
    p.add_argument("--terrain-resolution", type=float, default=5, help="Metric terrain grid spacing (m)")
    p.add_argument("--terrain-crs", help="Metric projected CRS; default is UTM zone at AOI centre")
    p.add_argument("--terrain-max-cells", type=int, default=2000000)
    p.add_argument("--rgb-max", type=float, help="RGB full scale; default is integer dtype maximum, or 1 for floating point")
    p.add_argument("--entropy-bins", type=int, default=16)
    p.add_argument("--edge-threshold", type=float, default=0.1, help="Sobel strength threshold for edge density")
    p.add_argument("--vari-epsilon", type=float, default=0.02, help="Minimum absolute VARI denominator on RGB normalized to [0,1]")
    p.add_argument("--clip-percentiles", type=float, nargs=2, default=[0.5, 99.5], help="Sample percentiles for winsorizing features; 0 100 disables")
    p.add_argument("--block-size", type=int, default=256, help="Processing block width in pixels")
    p.add_argument("--sieve-area-m2", type=int, default=0, help="Remove connected regions below this whole-m2 area after clustering; 0 disables")
    p.add_argument("--sieve-connectivity", type=int, choices=[4, 8], default=8)
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    args = p.parse_args()
    if args.gmm_n_init < 1 or args.gmm_max_iter < 1 or not math.isfinite(args.gmm_reg_covar) or args.gmm_reg_covar <= 0:
        p.error("GMM initializations/iterations must be positive integers; covariance regularization must be finite and positive")
    if args.gmm_probability and args.algorithm != "gmm":
        p.error("--gmm-probability requires --algorithm gmm")
    if args.sieve_area_m2 < 0:
        p.error("--sieve-area-m2 must be a nonnegative integer; 0 disables")
    if args.k_search is not None and not 1 <= args.k_search[0] <= args.k_search[1] <= 254:
        p.error("--k-search requires 1 <= MIN <= MAX <= 254")
    if args.k_search_only and args.k_search is None:
        p.error("--k-search-only requires --k-search MIN MAX")
    if args.dem_only and args.k_search is not None:
        p.error("--dem-only cannot be combined with --k-search")
    if args.k_search_only and args.sieve_area_m2:
        p.error("--k-search-only does not produce a cluster raster to sieve")
    if args.k_repeats < 1 or args.silhouette_samples < 3 or args.k_plot_samples < 1:
        p.error("--k-repeats >= 1; --silhouette-samples >= 3; --k-plot-samples >= 1")
    args.with_dem = args.with_dem or args.dem_only
    allowed = {"rgb", "hsv", "vegetation", "texture", "edge", "elevation", "terrain", "curvature", "dsm"}
    args.features = ([v.strip() for v in args.features.split(",")] if args.features else
                     ["rgb", "vegetation", "texture", "edge"] + (["elevation", "terrain"] if args.with_dem else []))
    if not args.features or len(set(args.features)) != len(args.features) or set(args.features)-allowed:
        p.error("Invalid or duplicate feature groups")
    if "dsm" in args.features and not args.dsm:
        p.error("DSM feature requires --dsm PATH for this image")
    if args.dsm and "dsm" not in args.features:
        p.error("--dsm requires dsm in --features; the supplied DSM must not be silently ignored")
    if args.dem_only and args.dsm:
        p.error("--dem-only downloads GSI DEM only; omit --dem-only to use DSM in classification")
    args.with_dem |= bool(set(args.features) & {"elevation", "terrain", "curvature"})
    args.weights = {group: 1.0 for group in allowed}
    args.weights.update(elevation=args.dem_weight, terrain=0.5, curvature=0.25)
    try:
        for entry in filter(None, args.group_weights.split(",")):
            key, value = entry.split("=")
            if key not in allowed or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError()
            args.weights[key] = float(value)
    except ValueError:
        p.error("--group-weights requires known groups and finite positive values; disable groups with --features")
    numeric = [*args.image_windows, *args.terrain_windows, args.terrain_resolution, args.vari_epsilon]
    if any(not math.isfinite(v) or v <= 0 for v in numeric):
        p.error("Window widths, terrain resolution and VARI epsilon must be finite and positive")
    if args.terrain_resolution < 5:
        p.error("--terrain-resolution must be at least 5 m because DEM5A may be used")
    if len(set(args.image_windows)) != len(args.image_windows) or len(set(args.terrain_windows)) != len(args.terrain_windows):
        p.error("Duplicate window widths are not supported")
    if args.rgb_max is not None and (not math.isfinite(args.rgb_max) or args.rgb_max <= 0):
        p.error("--rgb-max must be finite and positive")
    if not 2 <= args.entropy_bins <= 64 or not 16 <= args.block_size <= 1024 or args.terrain_max_cells < 1:
        p.error("entropy-bins: 2..64; block-size: 16..1024; terrain-max-cells: positive")
    if not math.isfinite(args.edge_threshold) or args.edge_threshold < 0:
        p.error("--edge-threshold must be finite and nonnegative")
    low, high = args.clip_percentiles
    if not 0 <= low < high <= 100:
        p.error("--clip-percentiles must satisfy 0 <= low < high <= 100")
    if not math.isfinite(args.dem_weight) or args.dem_weight <= 0:
        p.error("--dem-weight must be a finite positive number")
    if not math.isfinite(args.cache_days) or args.cache_days < 0 or args.tile_limit < 1:
        p.error("--cache-days must be finite and nonnegative; --tile-limit must be positive")
    if not 2 <= args.clusters <= 254:
        p.error("--clusters must be between 2 and 254")
    if not args.k_search_only and args.samples < args.clusters * 10:
        p.error("--samples must be at least ten times --clusters")
    if args.samples < 2:
        p.error("--samples must be at least 2")
    if min(args.bands) < 1 or len(set(args.bands)) != 3:
        p.error("--bands must contain three different positive band numbers")
    if args.bbox:
        west, south, east, north = args.bbox
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            p.error("Invalid WGS84 bbox; dateline-crossing bboxes are not supported")
    return args


def main():
    args = arguments()
    # Delay imports so --help works before installing GIS dependencies.
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask, geometry_window
    from rasterio.warp import transform_geom
    from rasterio.windows import Window, transform as window_transform
    from cluster_models import fit_clusterer, model_centers
    from sklearn.preprocessing import StandardScaler

    if args.out.exists():
        raise ValueError("Output directory already exists. Choose a new --out directory.")
    with rasterio.open(args.image) as src, ExitStack() as resources:
        if src.crs is None:
            raise ValueError("Input image has no CRS; georeference it before classification.")
        if max(args.bands) > src.count:
            raise ValueError("Requested band number is not present in the image.")
        if args.rgb_max is None:
            dtype = np.dtype(src.dtypes[args.bands[0]-1])
            args.rgb_max = float(np.iinfo(dtype).max) if dtype.kind in "ui" else 1.0
        shapes = None
        if args.bbox:
            w, s, e, n = args.bbox
            # Densify geographic edges before reprojection.
            xs = np.linspace(w, e, 65).tolist()
            ys = np.linspace(s, n, 65).tolist()
            ring = ([[x, s] for x in xs] + [[e, y] for y in ys[1:]] +
                    [[x, n] for x in xs[-2::-1]] + [[w, y] for y in ys[-2::-1]])
            shapes = [transform_geom("EPSG:4326", src.crs,
                      {"type": "Polygon", "coordinates": [ring]})]
        elif args.aoi:
            import fiona
            options = {"layer": args.layer} if args.layer else {}
            # KML availability depends on the installed GDAL/Fiona build.
            try:
                collection = fiona.open(args.aoi, **options)
            except Exception as exc:
                raise ValueError("Cannot open AOI. For KML driver issues, convert to GeoJSON in GIS software.") from exc
            with collection as features:
                aoi_crs = args.aoi_crs or features.crs_wkt or features.crs
                if not aoi_crs:
                    raise ValueError("AOI has no CRS. Supply --aoi-crs explicitly.")
                shapes = []
                for feature in features:
                    geom = feature["geometry"]
                    if geom is None:
                        continue
                    if geom["type"] not in ("Polygon", "MultiPolygon"):
                        raise ValueError("AOI must contain only polygons or multipolygons.")
                    shapes.append(transform_geom(aoi_crs, src.crs, geom))
                if not shapes:
                    raise ValueError("AOI contains no polygon geometry.")
        try:
            crop = geometry_window(src, shapes) if shapes else Window(0, 0, src.width, src.height)
        except rasterio.errors.WindowError as exc:
            raise ValueError("AOI does not overlap the image.") from exc
        width, height = int(crop.width), int(crop.height)
        output_transform = window_transform(crop, src.transform)
        dem_data = None
        dem_info = None
        client = None
        args.out.mkdir(parents=True)
        if args.with_dem:
            from gsi_dem import prepare_dem, TileClient
            cache = args.cache_dir or args.out.parent / "gsi_tile_cache"
            client = TileClient(cache, args.tile_limit, args.cache_days, dem_source=args.dem_source)
            dem_info = prepare_dem(src, crop, shapes, args.bands, args.out, cache,
                                   args.tile_limit, args.cache_days, client=client)
            if args.dem_only:
                print(f"DEM outputs saved to: {args.out.resolve()}", flush=True)
                return
            if dem_info["counts"]["missing"] and "elevation" in args.features:
                print("WARNING: pixels without the selected DEM or its fallback will be excluded from clustering.", flush=True)
            dem_data = resources.enter_context(rasterio.open(args.out / "dem.tif"))

        from feature_engine import FeatureBuilder, NODATA
        from runtime_utils import PrioritySampler, Progress
        builder = FeatureBuilder(src, crop, shapes, args, args.out, resources, dem_data, client)
        feature_names, feature_groups = builder.names, builder.groups
        dimensions = len(feature_names)
        weights = np.array([args.weights[g]/math.sqrt(feature_groups.count(g)) for g in feature_groups])
        with (args.out/"feature_catalog.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["band", "feature", "group", "group_weight", "effective_weight_after_standardization"])
            for i, (name, group, weight) in enumerate(zip(feature_names, feature_groups, weights), 1):
                writer.writerow([i, name, group, args.weights[group], weight])

        # Random-priority reservoir: a uniform sample across all valid pixels,
        # bounded in memory, without favouring small/large image blocks.
        sampler = PrioritySampler(args.samples, dimensions, args.seed)
        valid_total = 0
        valid_per_feature = np.zeros(dimensions, dtype=np.int64)
        print(f"Pass 1/2: writing {dimensions} features and collecting samples...", flush=True)
        total_blocks = math.ceil(width/args.block_size)*math.ceil(height/args.block_size)
        print(f"Area: {width:,} x {height:,} pixels; {total_blocks:,} blocks; "
              f"source tiled={src.profile.get('tiled', False)}, block shapes={src.block_shapes}", flush=True)
        print(f"Intermediate features: {width*height*dimensions*4/1024**3:.2f} GiB before compression. "
              "All area pixels are scanned even when --samples is small.", flush=True)
        pass_one = Progress("Pass 1/2", total_blocks)
        feature_profile = dict(driver="GTiff", width=width, height=height, count=dimensions,
                               dtype="float32", crs=src.crs, transform=output_transform, nodata=NODATA,
                               tiled=True, compress="deflate", blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        with rasterio.open(args.out/"features.tif", "w", **feature_profile) as dst:
            for index, name in enumerate(feature_names, 1):
                dst.set_band_description(index, name)
            for completed, (local, data, valid) in enumerate(builder.tiles(), 1):
                valid_per_feature += np.isfinite(data).sum(axis=(0, 1))
                dst.write(np.moveaxis(np.where(np.isfinite(data), data, NODATA), -1, 0), window=local)
                values = data[valid].astype("float64")
                valid_total += len(values)
                sampler.update(values)
                pass_one.update(completed)
        sample = sampler.values
        print(f"Feature scan complete: {valid_total:,} valid pixels, {len(sample):,} samples. "
              f"Preparing and training {'GMM' if args.algorithm == 'gmm' else 'MiniBatchKMeans'}...", flush=True)
        required_clusters = 1 if args.k_search_only else args.clusters
        if len(sample) < max(2, required_clusters):
            raise ValueError("Too few fully valid feature pixels. Check features.tif, NoData, neighbourhood sizes and DEM coverage.")
        if len(np.unique(sample, axis=0)) < required_clusters:
            raise ValueError("Fewer distinct feature vectors than requested clusters.")
        clip_low, clip_high = np.percentile(sample, args.clip_percentiles, axis=0)
        for name in ("hue_cos_s", "hue_sin_s"):
            if name in feature_names:
                index = feature_names.index(name)
                clip_low[index], clip_high[index] = -1, 1
        sample = np.clip(sample, clip_low, clip_high)
        if len(np.unique(sample, axis=0)) < required_clusters:
            raise ValueError("Percentile clipping leaves too few distinct feature vectors. Reduce clipping or cluster count.")
        scaler = StandardScaler().fit(sample)
        # Preserve isotropic circular distance and saturation attenuation of hue.
        if "hue_cos_s" in feature_names:
            indices = [feature_names.index("hue_cos_s"), feature_names.index("hue_sin_s")]
            # A floor prevents near-grey colour noise being amplified to unit variance.
            shared = max(0.25, math.sqrt(float(np.mean(scaler.var_[indices]))))
            scaler.scale_[indices] = shared
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update(valid_pixels=valid_total, sampled_pixels=len(sample),
                      image_crs=src.crs.to_string(), image_width=width, image_height=height,
                      feature_names=feature_names, feature_groups=feature_groups,
                      valid_pixels_per_feature=dict(zip(feature_names, map(int, valid_per_feature))),
                      feature_metadata=builder.metadata,
                      standardization="sample percentile clipping; per-feature standardization (shared hue pair scale); group_weight/sqrt(group feature count)",
                      clip_low=clip_low.tolist(), clip_high=clip_high.tolist(),
                      scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                      feature_weights=weights.tolist(), dem_info="dem_info.json" if args.with_dem else None,
                      versions={"numpy": np.__version__, "rasterio": rasterio.__version__})
        import sklearn
        import scipy
        config["versions"].update({"scikit-learn": sklearn.__version__, "scipy": scipy.__version__})
        scaled_sample = scaler.transform(sample) * weights
        candidate_models = {}
        if args.k_search is not None:
            from k_search import evaluate_k
            candidate_models, search_info = evaluate_k(scaled_sample, *args.k_search, args.out/"k_search",
                seed=args.seed, repeats=args.k_repeats, silhouette_samples=args.silhouette_samples,
                plot_samples=args.k_plot_samples, algorithm=args.algorithm, gmm_covariance=args.gmm_covariance,
                gmm_n_init=args.gmm_n_init, gmm_max_iter=args.gmm_max_iter, gmm_reg_covar=args.gmm_reg_covar)
            config["k_search_result"] = search_info
            config["k_search_result"]["applied_k"] = None if args.k_search_only else args.clusters
            if args.k_search_only:
                (args.out/"run_info.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"K comparison complete: {args.out/'k_search'}; no cluster raster requested.", flush=True)
                return
        model = candidate_models.get(args.clusters)
        if model is None:
            model = fit_clusterer(scaled_sample, args.clusters, seed=args.seed, algorithm=args.algorithm,
                gmm_covariance=args.gmm_covariance, gmm_n_init=args.gmm_n_init,
                gmm_max_iter=args.gmm_max_iter, gmm_reg_covar=args.gmm_reg_covar)
        print(f"{'GMM' if args.algorithm == 'gmm' else 'MiniBatchKMeans'} training complete.", flush=True)
        config["clustering_model"] = dict(algorithm=args.algorithm)
        if args.algorithm == "gmm":
            config["clustering_model"].update(covariance_type=model.covariance_type,
                converged=bool(model.converged_), iterations=int(model.n_iter_),
                aic=float(model.aic(scaled_sample)), bic=float(model.bic(scaled_sample)),
                probability_output="cluster_probability.tif" if args.gmm_probability else None,
                note="Membership probabilities are not semantic classification accuracy. Covariance estimation can absorb feature scale weights.")
        centers = scaler.inverse_transform(model_centers(model) / weights)
        counts = np.zeros(args.clusters+1, dtype="int64")
        colors = np.random.default_rng(args.seed).integers(40, 241, size=(args.clusters, 3))
        palette = {0: (0, 0, 0, 0)}
        palette.update({i+1: (*map(int, rgb), 255) for i, rgb in enumerate(colors)})
        profile = dict(driver="GTiff", width=width, height=height, count=1,
                       dtype="uint8", crs=src.crs, transform=output_transform,
                       nodata=0, compress="deflate", tiled=True,
                       blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        print("Pass 2/2: classifying image blocks...", flush=True)
        probability_context = (rasterio.open(args.out/"cluster_probability.tif", "w",
            **dict(profile, dtype="float32", nodata=-9999.0)) if args.gmm_probability else nullcontext(None))
        with rasterio.open(args.out / "features.tif") as feature_src, rasterio.open(args.out / "clusters.tif", "w", **profile) as dst, probability_context as probability_dst:
            dst.write_colormap(1, palette)
            if probability_dst:
                probability_dst.set_band_description(1, "maximum_GMM_membership_probability")
                probability_dst.update_tags(description="Maximum GMM posterior component membership; not vegetation classification accuracy. Refers to original clusters.tif before sieving.")
            total = math.ceil(width/256)*math.ceil(height/256)
            pass_two = Progress("Pass 2/2", total)
            for completed, (_, local) in enumerate(feature_src.block_windows(1), 1):
                block = feature_src.read(window=local, masked=True)
                data = np.moveaxis(block.data, 0, -1)
                valid = ~np.ma.getmaskarray(block).any(axis=0) & np.isfinite(data).all(axis=-1)
                classified = np.zeros(valid.shape, dtype="uint8")
                probability = np.full(valid.shape, -9999.0, dtype="float32") if probability_dst else None
                if valid.any():
                    values = np.clip(data[valid].astype("float64"), clip_low, clip_high)
                    transformed = scaler.transform(values) * weights
                    if probability_dst:
                        memberships = model.predict_proba(transformed)
                        labels = memberships.argmax(axis=1) + 1
                        probability[valid] = memberships.max(axis=1)
                    else:
                        labels = model.predict(transformed) + 1
                    classified[valid] = labels.astype("uint8")
                    counts += np.bincount(labels, minlength=args.clusters+1)
                dst.write(classified, 1, window=local)
                if probability_dst:
                    probability_dst.write(probability, 1, window=local)
                pass_two.update(completed)
            dst.update_tags(description="Unsupervised clusters. IDs are not vegetation classes.",
                            algorithm=args.algorithm, seed=args.seed, rgb_bands=",".join(map(str, args.bands)))
        # Projected grid areas only; geographic degrees must never be treated as metres.
        pixel_area = None
        if src.crs.is_projected:
            try:
                factor = src.crs.linear_units_factor[1]
                pixel_area = abs(output_transform.a*output_transform.e -
                                 output_transform.b*output_transform.d) * factor**2
            except (ValueError, rasterio.errors.CRSError):
                pass
        with (args.out / "class_labels.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["cluster_id", "class_name", "pixel_count", "grid_area_m2",
                             *[f"{name}_center" for name in feature_names]])
            for i in range(args.clusters):
                writer.writerow([i+1, "", int(counts[i+1]),
                                 "" if pixel_area is None else round(counts[i+1]*pixel_area, 3),
                                 *centers[i].round(6).tolist()])
        if args.sieve_area_m2 > 0:
            config["sieve"] = {"complete": False, "minimum_area_m2": args.sieve_area_m2}
            (args.out / "run_info.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            from sieve_clusters import sieve_classification
            config["sieve"] = sieve_classification(args.out/"clusters.tif", args.out,
                                                   args.sieve_area_m2, args.sieve_connectivity)
        (args.out / "run_info.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Done: {args.out.resolve()}\nValid pixels: {valid_total:,}", flush=True)


if __name__ == "__main__":
    main()
