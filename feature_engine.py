"""Spatial features with image halos and a separate metric terrain grid."""
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import Window, transform as window_transform
from scipy import ndimage as ndi

NODATA = -9999.0


def aligned_dsm(path, src, crop, resources):
    """Open one-band surface elevations on the cropped image grid, lazily."""
    from rasterio.warp import transform_bounds
    if not path:
        raise ValueError("DSM feature requires a --dsm GeoTIFF for this image.")
    native = resources.enter_context(rasterio.open(path))
    if native.count != 1 or not native.crs or np.dtype(native.dtypes[0]).kind not in "fiu":
        raise ValueError("DSM must be a georeferenced, single-band numeric raster with elevation values in metres.")
    unit = (native.units[0] or "").strip().lower()
    if unit and unit not in {"m", "metre", "meter", "metres", "meters"}:
        raise ValueError(f"DSM vertical unit must be metres; found {unit!r}. Convert it before use.")
    if native.scales[0] != 1 or native.offsets[0] != 0:
        raise ValueError("DSM band scale/offset must be 1/0. Export physical elevation values in metres before use.")
    grid = window_transform(crop, src.transform)
    # Bounding-box validation is conservative; pixel masks handle gaps and shapes.
    projected = transform_bounds(native.crs, src.crs, *native.bounds, densify_pts=21)
    # Use all four corners, including rotated input grids.
    corners = [grid*(x, y) for x, y in ((0, 0), (crop.width, 0), (0, crop.height), (crop.width, crop.height))]
    xs, ys = zip(*corners)
    if projected[2] <= min(xs) or projected[0] >= max(xs) or projected[3] <= min(ys) or projected[1] >= max(ys):
        raise ValueError("DSM does not overlap the selected image area.")
    vrt = resources.enter_context(WarpedVRT(native, crs=src.crs, transform=grid,
        width=int(crop.width), height=int(crop.height), dtype="float32",
        resampling=rasterio.enums.Resampling.bilinear, nodata=float("nan")))
    metadata = dict(path=str(Path(path).resolve()), crs=native.crs.to_string(),
        width=native.width, height=native.height, nodata=native.nodata,
        vertical_unit="metre", source_unit=unit or "unspecified (assumed metres)",
        source_transform=list(native.transform), resampling="bilinear", band=1,
        meaning="absolute surface elevation, not canopy height above ground",
        missing_policy="exclude pixels without valid DSM; no DEM fallback")
    return vrt, metadata


def window_size(width_m, pixel_m):
    # Closest odd width; at least 3 pixels for a meaningful neighbourhood.
    return max(3, int(2 * round((width_m / pixel_m - 1) / 2) + 1))


def box_mean(values, valid, size):
    count = ndi.uniform_filter(valid.astype(np.float64), size=size, mode="constant")
    total = ndi.uniform_filter(np.where(valid, values, 0).astype(np.float64), size=size, mode="constant")
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return mean, count >= 1 - 1e-9


def image_features(rgb, valid, groups, sizes, entropy_bins=16, edge_threshold=.1, vari_epsilon=.02):
    """RGB is in [0,1]. Return named arrays; undefined values remain NaN."""
    r, g, b = np.moveaxis(rgb, -1, 0)
    arrays, names, categories = [], [], []
    def add(name, group, value, mask=valid):
        arrays.append(np.where(mask, value, np.nan).astype(np.float32))
        names.append(name)
        categories.append(group)
    if "rgb" in groups:
        for name, value in zip(("red", "green", "blue"), (r, g, b)):
            add(name, "rgb", value)
    if "hsv" in groups:
        maximum, minimum = rgb.max(axis=-1), rgb.min(axis=-1)
        delta = maximum - minimum
        saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
        hue = np.zeros_like(delta)
        nz = delta > 0
        # Mutually exclusive branches make the boundary colours deterministic.
        red = nz & (maximum == r)
        green = nz & ~red & (maximum == g)
        blue = nz & ~red & ~green
        hue[red] = ((g[red]-b[red])/delta[red]) % 6
        hue[green] = (b[green]-r[green])/delta[green] + 2
        hue[blue] = (r[blue]-g[blue])/delta[blue] + 4
        angle = hue * (2*np.pi/6)
        add("hue_cos_s", "hsv", saturation*np.cos(angle))
        add("hue_sin_s", "hsv", saturation*np.sin(angle))
        add("saturation", "hsv", saturation)
        add("value", "hsv", maximum)
    if "vegetation" in groups:
        total = r+g+b
        exg = np.divide(2*g-r-b, total, out=np.zeros_like(total), where=total > 0)
        denominator = g+r-b
        vari = np.divide(g-r, denominator, out=np.zeros_like(total), where=np.abs(denominator) >= vari_epsilon)
        add("exg_normalized", "vegetation", exg, valid & (total > 0))
        add("vari", "vegetation", vari, valid & (np.abs(denominator) >= vari_epsilon))
    # Avoid allocating grayscale buffers for RGB-only and other colour-only runs.
    gray = ((.299*r + .587*g + .114*b).astype(np.float64)
            if set(groups) & {"texture", "edge"} else None)
    if "texture" in groups:
        bins = np.minimum((gray*entropy_bins).astype(np.int32), entropy_bins-1)
        for label, size in sizes:
            mean, support = box_mean(gray, valid, size)
            square, _ = box_mean(gray*gray, valid, size)
            add(f"gray_std_{label}", "texture", np.sqrt(np.maximum(0, square-mean*mean)), support)
            entropy = np.zeros_like(gray, dtype=np.float64)
            for level in range(entropy_bins):
                probability, _ = box_mean((bins == level).astype(np.float32), valid, size)
                entropy -= probability*np.log2(np.maximum(probability, 1e-30))
            add(f"gray_entropy_{label}", "texture", entropy, support)
    if "edge" in groups:
        # Sobel / 8: intensity difference per image pixel (not derivative per metre).
        gx = ndi.sobel(np.where(valid, gray, 0), axis=1, mode="constant")/8
        gy = ndi.sobel(np.where(valid, gray, 0), axis=0, mode="constant")/8
        strength = np.hypot(gx, gy)
        support = ndi.minimum_filter(valid.astype(np.uint8), size=3, mode="constant") > 0
        add("sobel_strength", "edge", strength, support)
        for label, size in sizes:
            density, full = box_mean((strength >= edge_threshold).astype(np.float32), support, size)
            add(f"edge_density_{label}", "edge", density, full)
    return arrays, names, categories


def terrain_features(z, resolution, widths, curvature=False):
    valid = np.isfinite(z)
    safe = np.where(valid, z, 0).astype(np.float64)
    # Central differences, with support validation before accepting any derivative.
    dy, dx = np.gradient(safe, resolution, resolution)
    support = ndi.minimum_filter(valid.astype(np.uint8), size=3, mode="constant") > 0
    arrays = [np.where(support, np.degrees(np.arctan(np.hypot(dx, dy))), np.nan)]
    names = ["slope_deg"]
    for width in widths:
        size = window_size(width, resolution)
        mean, full = box_mean(safe, valid, size)
        maximum = ndi.maximum_filter(np.where(valid, z, -np.inf), size=size, mode="constant", cval=-np.inf)
        minimum = ndi.minimum_filter(np.where(valid, z, np.inf), size=size, mode="constant", cval=np.inf)
        label = f"{width:g}m"
        arrays.extend((np.where(full, maximum-minimum, np.nan), np.where(full, z-mean, np.nan)))
        names.extend((f"relief_{label}", f"tpi_{label}"))
    if curvature:
        # A smoothed Laplacian approximation; not profile or plan curvature.
        smooth = ndi.gaussian_filter(safe, sigma=1, mode="constant", truncate=4)
        laplacian = ndi.laplace(smooth, mode="constant") / resolution**2
        full = ndi.minimum_filter(valid.astype(np.uint8), size=13, mode="constant") > 0
        arrays.append(np.where(full, laplacian, np.nan))
        names.append("curvature_laplacian_per_m")
    return [np.asarray(v, dtype=np.float32) for v in arrays], names


def local_metric_geometry(src, crop, specified_crs=None):
    affine = window_transform(crop, src.transform)
    def xy(col, row):
        return affine.a*col+affine.b*row+affine.c, affine.d*col+affine.e*row+affine.f
    c, r = crop.width/2, crop.height/2
    x, y = xy(c, r)
    lon, lat = transform(src.crs, "EPSG:4326", [x], [y])
    if not (-80 <= lat[0] <= 84):
        raise ValueError("Automatic UTM selection requires latitude between -80 and 84 degrees.")
    zone = min(60, max(1, int((lon[0]+180)//6)+1))
    crs = rasterio.crs.CRS.from_user_input(specified_crs or f"EPSG:{(32600 if lat[0]>=0 else 32700)+zone}")
    if not crs.is_projected or not math.isclose(crs.linear_units_factor[1], 1):
        raise ValueError("--terrain-crs must be a projected CRS using metres.")
    xx, yy = zip(*(xy(cc, rr) for cc, rr in ((c, r), (c+1, r), (c, r+1))))
    mx, my = transform(src.crs, crs, xx, yy)
    dx = math.hypot(mx[1]-mx[0], my[1]-my[0])
    dy = math.hypot(mx[2]-mx[0], my[2]-my[0])
    if min(dx, dy) <= 0 or not all(math.isfinite(v) for v in (dx, dy)):
        raise ValueError("Cannot determine image pixel dimensions in metres")
    # Densified crop perimeter also covers rotated input rasters.
    perimeter = []
    for fraction in np.linspace(0, 1, 33):
        perimeter.extend((xy(fraction*crop.width, 0), xy(fraction*crop.width, crop.height),
                          xy(0, fraction*crop.height), xy(crop.width, fraction*crop.height)))
    px, py = zip(*perimeter)
    bx, by = transform(src.crs, crs, px, py)
    if not np.isfinite(bx).all() or not np.isfinite(by).all():
        raise ValueError("Cannot transform image bounds to metric analysis CRS")
    if max(max(bx)-min(bx), max(by)-min(by)) > 100000:
        raise ValueError("Use an AOI smaller than 100 km for locally defined image feature windows.")
    return crs, dx, dy, (min(bx), min(by), max(bx), max(by))


def prepare_terrain(src, crop, args, out, client, crs, bounds):
    from gsi_dem import sample_elevation
    resolution = args.terrain_resolution
    padding = max(max(args.terrain_windows)/2 + 2*resolution, 7*resolution)
    left = math.floor((bounds[0]-padding)/resolution)*resolution
    bottom = math.floor((bounds[1]-padding)/resolution)*resolution
    right = math.ceil((bounds[2]+padding)/resolution)*resolution
    top = math.ceil((bounds[3]+padding)/resolution)*resolution
    width, height = int(round((right-left)/resolution)), int(round((top-bottom)/resolution))
    if width*height > args.terrain_max_cells:
        raise ValueError(f"Terrain grid has {width*height:,} cells; limit is {args.terrain_max_cells:,}. Reduce the AOI or increase --terrain-resolution.")
    affine = from_origin(left, top, resolution, resolution)
    z = np.full((height, width), np.nan, dtype=np.float32)
    source = np.zeros((height, width), dtype=np.uint8)
    print(f"Terrain grid: {width} x {height}, {resolution:g} m, {crs}", flush=True)
    for row in range(0, height, 256):
        for col in range(0, width, 256):
            h, w = min(256, height-row), min(256, width-col)
            rr, cc = np.mgrid[row:row+h, col:col+w]
            xx = left+(cc.ravel()+.5)*resolution
            yy = top-(rr.ravel()+.5)*resolution
            mx, my = transform(crs, "EPSG:3857", xx.tolist(), yy.tolist())
            values, codes = sample_elevation(client, np.asarray(mx), np.asarray(my))
            z[row:row+h, col:col+w] = values.reshape(h, w)
            source[row:row+h, col:col+w] = codes.reshape(h, w)
    if resolution < 5 and np.any(source == 5):
        raise ValueError("DEM5A is used inside the buffered terrain grid. Set --terrain-resolution to 5 m or coarser to avoid derivatives from upsampled 5 m data.")
    arrays, names = terrain_features(z, resolution, args.terrain_windows, "curvature" in args.features)
    groups = ["terrain"]*(1+2*len(args.terrain_windows))
    if "curvature" in args.features:
        groups.append("curvature")
    keep = [i for i, group in enumerate(groups) if group in args.features]
    arrays, names, groups = [arrays[i] for i in keep], [names[i] for i in keep], [groups[i] for i in keep]
    profile = dict(driver="GTiff", width=width, height=height, crs=crs, transform=affine,
                   tiled=True, compress="deflate", blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
    def write(path, values, labels, dtype, nodata):
        with rasterio.open(out/path, "w", count=len(values), dtype=dtype, nodata=nodata, **profile) as dst:
            for index, (array, label) in enumerate(zip(values, labels), 1):
                dst.write(np.where(np.isfinite(array), array, nodata).astype(dtype), index)
                dst.set_band_description(index, label)
            dst.update_tags(attribution="国土地理院の標高タイルを加工して作成")
    write("terrain_dem.tif", [z], ["elevation_m"], "float32", NODATA)
    write("terrain_source.tif", [source], ["0=missing,1=DEM1A,5=DEM5A"], "uint8", 0)
    write("terrain_features.tif", arrays, names, "float32", NODATA)
    metadata = dict(crs=crs.to_string(), resolution_m=resolution, width=width, height=height,
                    padding_m=padding, derivative_support="all contributing DEM cells must be valid",
                    curvature_definition="Laplacian after Gaussian sigma=1 terrain cell; positive=concave bowl",
                    windows=[dict(requested_m=v, cells=window_size(v, resolution), actual_m=window_size(v, resolution)*resolution) for v in args.terrain_windows],
                    source=client.dem_source, source_counts={str(code): int((source == code).sum()) for code in (0, 1, 5)},
                    tiles=list(client.records.values()))
    return names, groups, metadata


class FeatureBuilder:
    def __init__(self, src, crop, shapes, args, out, resources, dem_data=None, client=None):
        self.src, self.crop, self.shapes, self.args = src, crop, shapes, args
        self.dem = dem_data
        self.terrain = None
        self.affine = window_transform(crop, src.transform)
        self.dsm = None
        self.sizes = []
        spatial = set(args.features) & {"texture", "edge", "terrain", "curvature"}
        self.metadata = {"groups": args.features, "rgb_max": args.rgb_max,
                         "hue_shared_scale_floor": 0.25,
                         "entropy_bins": args.entropy_bins, "edge_threshold": args.edge_threshold,
                         "vari_epsilon": args.vari_epsilon}
        if "dsm" in args.features:
            self.dsm, self.metadata["dsm"] = aligned_dsm(getattr(args, "dsm", None), src, crop, resources)
            print("DSM: using local surface elevations (metres), bilinear alignment; missing pixels are excluded.", flush=True)
        if spatial:
            crs, dx, dy, bounds = local_metric_geometry(src, crop, args.terrain_crs)
            self.sizes = [(f"{v:g}m", (window_size(v, dy), window_size(v, dx))) for v in args.image_windows]
            self.metadata.update(image_pixel_m_at_aoi_centre=[dx, dy],
                                 image_windows=[dict(requested_m=v, rows=s[0], cols=s[1],
                                                    actual_height_m=s[0]*dy, actual_width_m=s[1]*dx)
                                                for v, (_, s) in zip(args.image_windows, self.sizes)],
                                 image_distance_note="Image windows use local pixel lengths at AOI centre; distances are approximate across the AOI.")
            if set(args.features) & {"terrain", "curvature"}:
                names, groups, info = prepare_terrain(src, crop, args, out, client, crs, bounds)
                native = resources.enter_context(rasterio.open(out/"terrain_features.tif"))
                self.terrain = resources.enter_context(WarpedVRT(native, crs=src.crs,
                    transform=self.affine, width=int(crop.width), height=int(crop.height),
                    resampling=rasterio.enums.Resampling.nearest, nodata=NODATA))
                self.terrain_names, self.terrain_groups = names, groups
                self.metadata["terrain"] = info
        image_spatial = set(args.features) & {"texture", "edge"}
        self.halo_y = max([s[0]//2 for _, s in self.sizes]+[0])+1 if image_spatial else 0
        self.halo_x = max([s[1]//2 for _, s in self.sizes]+[0])+1 if image_spatial else 0
        if max(self.halo_y, self.halo_x) > 1024:
            raise ValueError("Image window needs a halo larger than 1024 pixels. Resample the image or reduce --image-windows.")
        dummy = np.ones((1, 1, 3), dtype=np.float32)*.5
        _, self.names, self.groups = image_features(dummy, np.ones((1, 1), bool), args.features,
            self.sizes, args.entropy_bins, args.edge_threshold, args.vari_epsilon)
        if "elevation" in args.features:
            self.names.append("elevation_m")
            self.groups.append("elevation")
        if self.terrain is not None:
            self.names += self.terrain_names
            self.groups += self.terrain_groups
        if self.dsm is not None:
            self.names.append("dsm_elevation_m")
            self.groups.append("dsm")
        if not self.names:
            raise ValueError("No features selected")

    def tiles(self):
        src, crop, args = self.src, self.crop, self.args
        for row in range(0, int(crop.height), args.block_size):
            for col in range(0, int(crop.width), args.block_size):
                h, w = min(args.block_size, int(crop.height)-row), min(args.block_size, int(crop.width)-col)
                local = Window(col, row, w, h)
                window = Window(crop.col_off+col-self.halo_x, crop.row_off+row-self.halo_y,
                                w+2*self.halo_x, h+2*self.halo_y)
                # Internal reads must use GDAL's normal block cache. Boundless
                # reads create a VRT even when the requested window is internal,
                # and can repeatedly decode entire compressed TIFF strips.
                left = max(0, int(window.col_off))
                top = max(0, int(window.row_off))
                right = min(src.width, int(window.col_off+window.width))
                bottom = min(src.height, int(window.row_off+window.height))
                clipped = Window(left, top, right-left, bottom-top)
                data = src.read(args.bands, window=clipped, masked=True)
                if clipped != window:
                    padded = np.ma.masked_all((3, int(window.height), int(window.width)), dtype=data.dtype)
                    offset_x, offset_y = left-int(window.col_off), top-int(window.row_off)
                    padded[:, offset_y:offset_y+data.shape[1], offset_x:offset_x+data.shape[2]] = data
                    data = padded
                valid = ~np.ma.getmaskarray(data).any(axis=0) & np.isfinite(data.data).all(axis=0)
                rgb = np.clip(np.nan_to_num(np.moveaxis(data.filled(0), 0, -1).astype(np.float32)/args.rgb_max,
                                           nan=0, posinf=0, neginf=0), 0, 1)
                arrays, _, _ = image_features(rgb, valid, args.features, self.sizes,
                    args.entropy_bins, args.edge_threshold, args.vari_epsilon)
                core = (slice(self.halo_y, self.halo_y+h), slice(self.halo_x, self.halo_x+w))
                arrays = [v[core] for v in arrays]
                valid = valid[core]
                if self.shapes:
                    valid &= geometry_mask(self.shapes, out_shape=(h, w), invert=True,
                                           transform=window_transform(local, self.affine))
                if "elevation" in args.features:
                    elevation = self.dem.read(1, window=local, masked=True)
                    arrays.append(elevation.filled(np.nan))
                if self.terrain is not None:
                    arrays.extend(self.terrain.read(window=local, masked=True).filled(np.nan))
                if self.dsm is not None:
                    arrays.append(self.dsm.read(1, window=local, masked=True).filled(np.nan))
                features = np.stack(arrays, axis=-1).astype(np.float32)
                features[~valid] = np.nan
                yield local, features, valid & np.isfinite(features).all(axis=-1)
