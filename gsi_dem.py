"""GSI PNG elevation tiles, sampled at output pixel centres (nearest neighbour)."""
import io
import json
import ssl
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

HALF_WORLD = 20037508.342789244
BASE = "https://cyberjapandata.gsi.go.jp/xyz"


def decode_png(payload):
    with Image.open(io.BytesIO(payload)) as image:
        if image.size != (256, 256) or image.mode not in ("RGB", "RGBA"):
            raise ValueError("Unexpected elevation tile size or colour mode")
        rgba = np.array(image)
    rgb = rgba[:, :, :3].astype(np.int32)
    code = rgb[:, :, 0] * 65536 + rgb[:, :, 1] * 256 + rgb[:, :, 2]
    invalid = code == 8388608
    if rgba.shape[2] == 4:
        invalid |= rgba[:, :, 3] == 0
    signed = np.where(code > 8388608, code - 16777216, code)
    heights = (signed * 0.01).astype(np.float32)
    heights[invalid] = np.nan
    return heights


class TileClient:
    def __init__(self, cache_dir, limit=2000, cache_days=7, dem_source="DEM5A"):
        if dem_source not in ("DEM1A", "DEM5A"):
            raise ValueError("dem_source must be DEM1A or DEM5A")
        self.dem_source = dem_source
        self.cache = Path(cache_dir)
        self.limit = limit
        self.cache_days = cache_days
        self.memory = OrderedDict()
        self.missing = set()
        self.records = {}
        self.last_request = 0.0
        import certifi
        self.context = ssl.create_default_context(cafile=certifi.where())

    def get(self, layer, z, x, y):
        allowed = {("dem5a_png", 15)}
        if self.dem_source == "DEM1A":
            allowed.add(("dem1a_png", 17))
        if (layer, z) not in allowed:
            raise ValueError("DEM5A mode permits only DEM5A at zoom 15; DEM1A mode also permits DEM1A at zoom 17")
        key = (layer, z, x, y)
        if key in self.missing:
            return None
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        if key not in self.records and len(self.records) >= self.limit:
            raise RuntimeError(f"Tile limit {self.limit} reached. Use a smaller AOI or increase --tile-limit.")
        path = self.cache / layer / str(z) / str(x) / f"{y}.png"
        url = f"{BASE}/{layer}/{z}/{x}/{y}.png"
        fresh = path.exists() and time.time() - path.stat().st_mtime < self.cache_days * 86400
        # cache_days=0 refreshes each tile once during this run.
        if path.exists() and key in self.records and self.records[key]["status"] != "missing_404":
            fresh = True
        values = None
        if fresh:
            try:
                values = decode_png(path.read_bytes())
            except (ValueError, OSError):
                fresh = False
        if not fresh:
            payload = self._download(url)
            if payload is None:
                self.missing.add(key)
                self.records[key] = {"url": url, "status": "missing_404"}
                return None
            values = decode_png(payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".part")
            temp.write_bytes(payload)
            temp.replace(path)
        self.records[key] = {"url": url, "status": "cache" if fresh else "downloaded",
                             "cached_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
        self.memory[key] = values
        if len(self.memory) > 64:
            self.memory.popitem(last=False)
        return values

    def _download(self, url):
        for attempt in range(3):
            delay = 0.1 - (time.monotonic() - self.last_request)
            if delay > 0:
                time.sleep(delay)
            self.last_request = time.monotonic()
            try:
                request = Request(url, headers={"User-Agent": "VegetationTrial/2.0 (GSI elevation tiles)"})
                with urlopen(request, timeout=15, context=self.context) as response:
                    payload = response.read(2_000_001)
                if len(payload) > 2_000_000:
                    raise RuntimeError("Unexpectedly large tile response")
                return payload
            except HTTPError as exc:
                if exc.code == 404:
                    return None
                if exc.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"Tile request failed: HTTP {exc.code}: {url}") from exc
                error = exc
            except (URLError, TimeoutError, OSError) as exc:
                error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Tile communication failed; it is not treated as missing DEM: {url}") from error


def sample_layer(client, layer, zoom, mx, my):
    """Sample native tile pixels; input arrays are EPSG:3857 coordinates."""
    size = (1 << zoom) * 256
    gx = np.floor((mx + HALF_WORLD) / (2 * HALF_WORLD) * size).astype(np.int64)
    gy = np.floor((HALF_WORLD - my) / (2 * HALF_WORLD) * size).astype(np.int64)
    inside = np.isfinite(mx) & np.isfinite(my) & (gx >= 0) & (gy >= 0) & (gx < size) & (gy < size)
    result = np.full(mx.shape, np.nan, dtype=np.float32)
    tx, ty = gx // 256, gy // 256
    ids = ty * (1 << zoom) + tx
    for tile_id in np.unique(ids[inside]):
        select = inside & (ids == tile_id)
        x, y = int(tx[select][0]), int(ty[select][0])
        tile = client.get(layer, zoom, x, y)
        if tile is not None:
            result[select] = tile[gy[select] % 256, gx[select] % 256]
    return result


def sample_dem5a(client, mx, my):
    """Use only DEM5A at native zoom 15; no fallback to another source."""
    heights = sample_layer(client, "dem5a_png", 15, mx, my)
    source = np.where(np.isfinite(heights), 5, 0).astype(np.uint8)
    return heights, source


def sample_elevation(client, mx, my):
    if client.dem_source == "DEM5A":
        return sample_dem5a(client, mx, my)
    heights = sample_layer(client, "dem1a_png", 17, mx, my)
    source = np.where(np.isfinite(heights), 1, 0).astype(np.uint8)
    missing = ~np.isfinite(heights)
    if missing.any():
        fallback, codes = sample_dem5a(client, mx[missing], my[missing])
        heights[missing], source[missing] = fallback, codes
    return heights, source


def prepare_dem(src, crop, shapes, bands, out, cache_dir, tile_limit=2000, cache_days=7, client=None):
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform
    from rasterio.windows import Window, transform as window_transform
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    client = client or TileClient(cache_dir, tile_limit, cache_days)
    width, height = int(crop.width), int(crop.height)
    affine = window_transform(crop, src.transform)
    profile = dict(driver="GTiff", width=width, height=height, count=1,
                   crs=src.crs, transform=affine, compress="deflate", tiled=True,
                   blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    counts = {"DEM1A": 0, "DEM5A": 0, "missing": 0, "outside_or_invalid_rgb": 0}
    info = {"complete": False, "attribution": "国土地理院の標高タイルを加工して作成",
            "specification": "https://maps.gsi.go.jp/development/demtile.html",
            "source": client.dem_source,
            "priority": (["dem1a_png/z17", "dem5a_png/z15"] if client.dem_source == "DEM1A" else ["dem5a_png/z15"]),
            "resampling": "nearest neighbour at orthomosaic pixel centres",
            "counts": counts, "cache_dir": str(Path(cache_dir).resolve()),
            "started_utc": datetime.now(timezone.utc).isoformat()}
    report = out / "dem_info.json"
    report.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Preparing DEM: " + ("DEM1A(z17) -> DEM5A(z15)" if client.dem_source == "DEM1A" else "DEM5A only (z15)") + "...", flush=True)
    try:
        with rasterio.open(out / "dem.tif", "w", dtype="float32", nodata=-9999.0, **profile) as dem, \
             rasterio.open(out / "dem_source.tif", "w", dtype="uint8", nodata=0, **profile) as source:
            source.write_colormap(1, {0: (0, 0, 0, 0), 1: (30, 160, 60, 255), 5: (240, 170, 30, 255)})
            dem.update_tags(attribution=info["attribution"], units="metres", resampling=info["resampling"])
            source.update_tags(classes="0=missing/outside/invalid RGB; 1=DEM1A; 5=DEM5A", selected_source=client.dem_source)
            for row in range(0, height, 512):
                for col in range(0, width, 512):
                    local = Window(col, row, min(512, width-col), min(512, height-row))
                    window = Window(crop.col_off+col, crop.row_off+row, local.width, local.height)
                    rgb = src.read(bands, window=window, masked=True)
                    valid = ~np.ma.getmaskarray(rgb).any(axis=0) & np.isfinite(rgb.data).all(axis=0)
                    if shapes:
                        valid &= geometry_mask(shapes, out_shape=valid.shape, invert=True,
                                               transform=window_transform(window, src.transform))
                    counts["outside_or_invalid_rgb"] += int((~valid).sum())
                    grid = np.full(valid.shape, -9999.0, dtype=np.float32)
                    origins = np.zeros(valid.shape, dtype=np.uint8)
                    if valid.any():
                        rr, cc = np.where(valid)
                        pc, pr = cc+col+0.5, rr+row+0.5
                        xs = affine.a*pc + affine.b*pr + affine.c
                        ys = affine.d*pc + affine.e*pr + affine.f
                        mx, my = transform(src.crs, "EPSG:3857", xs.tolist(), ys.tolist())
                        mx, my = np.asarray(mx), np.asarray(my)
                        if not (np.isfinite(mx).all() and np.isfinite(my).all()):
                            raise ValueError("Image coordinates cannot be transformed to Web Mercator.")
                        heights, codes = sample_elevation(client, mx, my)
                        grid[valid] = np.where(np.isfinite(heights), heights, -9999.0)
                        origins[valid] = codes
                        counts["DEM1A"] += int((codes == 1).sum())
                        counts["DEM5A"] += int((codes == 5).sum())
                        counts["missing"] += int((codes == 0).sum())
                    dem.write(grid, 1, window=local)
                    source.write(origins, 1, window=local)
                print(f"DEM rows: {min(row+512, height)}/{height}; unique tiles: {len(client.records)}", flush=True)
        info["complete"] = True
    finally:
        info["tiles"] = list(client.records.values())
        info["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DEM coverage (pixels): {counts}", flush=True)
    return info
