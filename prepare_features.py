"""Rebuild raw training features from the original feature configuration, without clustering."""
import argparse
import json
from pathlib import Path
import rasterio

from supervised_core import recipe_from_config
from supervised_io import generate_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--dsm", type=Path, help="DSM for this image; required only by a DSM feature recipe")
    parser.add_argument("--feature-config", type=Path, required=True)
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--whole-image", action="store_true", help="Use full image instead of saved bbox/AOI")
    region.add_argument("--bbox", type=float, nargs=4)
    region.add_argument("--aoi", type=Path)
    parser.add_argument("--layer")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--tile-limit", type=int)
    parser.add_argument("--terrain-max-cells", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new --out directory")
    config = json.loads(args.feature_config.read_text(encoding="utf-8"))
    recipe = recipe_from_config(config)
    bbox, aoi = args.bbox, args.aoi
    if bbox is None and aoi is None and not args.whole_image:
        bbox, aoi = config.get("bbox"), config.get("aoi")
    layer = args.layer or config.get("layer")
    args.out.mkdir(parents=True)
    features, metadata = generate_features(args.image, recipe, args.out, bbox, aoi, layer,
        cache_dir=args.cache_dir, tile_limit=args.tile_limit or recipe.get("tile_limit", 2000),
        terrain_max_cells=args.terrain_max_cells or recipe.get("terrain_max_cells", 2000000), dsm=args.dsm)
    config.update(image=str(args.image), out=str(args.out), bbox=bbox, aoi=str(aoi) if aoi else None,
                  layer=layer, dsm=str(args.dsm.resolve()) if args.dsm else None, feature_metadata=metadata)
    with rasterio.open(features) as src:
        config.update(image_width=src.width, image_height=src.height, image_crs=src.crs.to_string())
    (args.out/"run_info.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Features saved: {features}", flush=True)


if __name__ == "__main__":
    main()
