"""Create reviewable paddy candidates from all semantic classes and RGB boundaries."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import fiona
import numpy as np
from PIL import Image
import rasterio
from rasterio.features import geometry_mask, rasterize, shapes
from rasterio.transform import from_origin, Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from rasterio.windows import Window, from_bounds, transform as window_transform
from scipy import ndimage as ndi
from shapely.geometry import shape, mapping, box
from shapely.ops import unary_union
from skimage.segmentation import watershed

from feature_engine import local_metric_geometry
from paddy_common import metadata_path, source_signature, validate_geometry, write_parcels
from runtime_utils import Progress
from supervised_core import read_classes


def plan_analysis_grid(bounds,resolution,max_cells,auto_resolution=False):
    """Plan within the cell limit BEFORE allocating any image arrays."""
    left,bottom,right,top=bounds
    dx,dy=right-left,top-bottom
    if (not all(math.isfinite(v) for v in (dx,dy,resolution)) or dx<=0 or dy<=0
            or resolution<=0 or max_cells<1):
        raise ValueError("Invalid parcel grid bounds, resolution or cell limit.")
    def dimensions(size):
        return max(1,math.ceil(dx/size)),max(1,math.ceil(dy/size))
    width,height=dimensions(resolution)
    requested_cells=width*height
    if requested_cells<=max_cells:
        return resolution,width,height,requested_cells
    low,high=resolution,max(resolution,dx,dy)
    # Monotonic bisection handles narrow grids and ceiling effects as well as rectangles.
    for _ in range(64):
        mid=(low+high)/2
        w,h=dimensions(mid)
        if w*h>max_cells:
            low=mid
        else:
            high=mid
    step=10**(math.floor(math.log10(high))-1)
    suggested=math.ceil(high/step)*step
    width,height=dimensions(suggested)
    while width*height>max_cells:
        suggested+=step
        width,height=dimensions(suggested)
    if not auto_resolution:
        raise ValueError(f"Parcel analysis grid has {requested_cells:,} cells; limit {max_cells:,}. "
            f"Set analysis pixel size to {suggested:g} m or larger, enable automatic resolution adjustment, or use a smaller classified area.")
    return suggested,width,height,requested_cells


def shape_metrics(geom):
    rectangle=geom.minimum_rotated_rectangle
    corners=np.asarray(rectangle.exterior.coords)[:4]
    lengths=np.linalg.norm(corners-np.roll(corners,-1,axis=0),axis=1)
    return float(geom.area),float(np.clip(geom.area/rectangle.area,0,1)),float(lengths.max()/lengths.min())


def directionality(gx,gy,mask):
    # Structure-tensor coherence is a directional-pattern cue, NOT proof of rice rows.
    xx=float(np.mean(gx[mask]**2)); yy=float(np.mean(gy[mask]**2)); xy=float(np.mean(gx[mask]*gy[mask]))
    return float(np.clip(math.hypot(xx-yy,2*xy)/(xx+yy+1e-12),0,1))


def select_region_seeds(sizes,resolution,seed_area,max_parcels,auto_seed_area=False):
    """Retain larger existing seeds, with deterministic tie thinning at the cutoff."""
    keep=sizes*resolution**2>=seed_area
    keep[0]=False
    before=int(keep.sum())
    if not before:
        raise ValueError("No region seeds found. Reduce seed inset/minimum seed area, or revise boundary threshold/resolution.")
    info=dict(requested_seed_area_m2=seed_area,effective_seed_area_m2=seed_area,
        seed_count_before=before,seed_count_after=before,seed_count_removed=0,
        max_parcels=max_parcels,adjusted=False,tie_thinning=False,auto_seed_area=bool(auto_seed_area))
    if before<=max_parcels:
        return keep,info
    if not auto_seed_area:
        raise ValueError(f"Too many region seeds ({before:,}); limit {max_parcels:,}. "
            f"Current seed minimum area is {seed_area:g} m2; one analysis pixel is {resolution**2:g} m2. "
            "Enable automatic seed adjustment (--auto-seed-area), increase seed minimum area, or use a smaller area.")
    eligible=np.flatnonzero(keep)
    pixel_sizes=sizes[eligible]
    cutoff=int(np.partition(pixel_sizes,before-max_parcels)[before-max_parcels])
    larger=eligible[pixel_sizes>cutoff]
    tied=eligible[pixel_sizes==cutoff]
    slots=max_parcels-len(larger)
    # IDs follow connected-component scan order. Spread equal-size selections across
    # that order rather than truncating the beginning of the image or using randomness.
    selected_ties=tied[np.linspace(0,len(tied)-1,slots,dtype=np.int64)] if slots else tied[:0]
    keep[:]=False
    keep[larger]=True
    keep[selected_ties]=True
    after=int(keep.sum())
    info.update(effective_seed_area_m2=float(cutoff*resolution**2),seed_count_after=after,
        seed_count_removed=before-after,adjusted=True,tie_thinning=len(tied)>slots,
        cutoff_pixels=cutoff,cutoff_tie_count=len(tied),cutoff_ties_kept=slots)
    return keep,info


def auto_regions(rgb,valid,resolution,boundary_threshold,gap_m,seed_inset_m,seed_area,max_parcels,
        auto_seed_area=False,diagnostics=None):
    print("Region boundaries: calculating RGB gradients...",flush=True)
    smooth=ndi.gaussian_filter(rgb,sigma=(.5/resolution,.5/resolution,0))
    gx=ndi.sobel(smooth,axis=1)/8
    gy=ndi.sobel(smooth,axis=0)/8
    gradient=np.sqrt(gx*gx+gy*gy).max(axis=2)
    del smooth,gx,gy
    radius=max(0,int(round(gap_m/resolution)))
    if radius>100:
        raise ValueError("Boundary gap closing radius exceeds 100 cells. Increase resolution or reduce gap closing distance.")
    boundary=(gradient>=boundary_threshold)&valid
    if radius:
        yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
        boundary=ndi.binary_closing(boundary,structure=xx*xx+yy*yy<=radius*radius)
    distance=ndi.distance_transform_edt(valid&~boundary)*resolution
    seeds,n=ndi.label((distance>=seed_inset_m)&valid&~boundary)
    del distance,boundary
    sizes=np.bincount(seeds.ravel())
    keep,info=select_region_seeds(sizes,resolution,seed_area,max_parcels,auto_seed_area)
    info["connected_seed_components"]=int(n)
    print(f"Region seeds: {info['seed_count_before']:,} eligible → {info['seed_count_after']:,} retained; "
        f"seed minimum area {seed_area:g} → {info['effective_seed_area_m2']:g} m2; limit {max_parcels:,}.",flush=True)
    if info["adjusted"]:
        print("区画の種を面積に基づいて自動調整しました。小さな種を除き、境界面積で同じ大きさの種が多い場合は画像内の順に均等に間引きます。"
            "区画が大きく統合されたり、一部の孤立域に候補が作られなくなることがあります。写真と照合してください。",flush=True)
    lut=np.zeros(len(sizes),"int32")
    lut[keep]=np.arange(1,int(keep.sum())+1,dtype="int32")
    seeds=lut[seeds]
    print("Region boundaries: watershed segmentation...",flush=True)
    # No grid seeds: uniform/clipped imagery is not turned into artificial rectangular fields.
    labels=watershed(gradient,seeds,mask=valid,connectivity=1).astype("int32")
    info["unassigned_valid_pixels"]=int(np.count_nonzero(valid&(labels==0)))
    info["valid_pixels"]=int(np.count_nonzero(valid))
    if info["unassigned_valid_pixels"]:
        print(f"Unseeded isolated areas: {info['unassigned_valid_pixels']:,} valid analysis pixels without a parcel proposal. "
            "The base vegetation map is unchanged.",flush=True)
    if diagnostics is not None:
        diagnostics.update(info)
    return labels,gradient


def context_fraction(geom,classes,valid,farm_ids,affine,context_m):
    if not farm_ids:
        return None
    outer=geom.buffer(context_m)
    window=from_bounds(*outer.bounds,transform=affine).round_offsets().round_lengths()
    try:
        window=window.intersection(Window(0,0,classes.shape[1],classes.shape[0]))
    except rasterio.errors.WindowError:
        return None
    if window.width<1 or window.height<1:
        return None
    r,c=int(window.row_off),int(window.col_off)
    h,w=int(window.height),int(window.width)
    trans=window_transform(window,affine)
    ring=geometry_mask([mapping(outer.difference(geom))],out_shape=(h,w),transform=trans,invert=True)
    ring &= valid[r:r+h,c:c+w]
    return float(np.isin(classes[r:r+h,c:c+w][ring],farm_ids).mean()) if ring.any() else None


def extract_candidates(image,classification,classes,out,resolution=.5,max_cells=12000000,
        min_area=50.,max_area=50000.,min_rect=.7,max_aspect=8.,score_threshold=.55,
        green_threshold=.05,boundary_threshold=.08,gap_m=.5,seed_inset_m=1.,seed_area=10.,
        context_m=20.,farm_classes="",parcels=None,parcel_layer=None,max_parcels=50000,bands=(1,2,3),rgb_max=None,
        auto_resolution=False,auto_seed_area=False):
    out=Path(out)
    numbers=[resolution,min_area,max_area,min_rect,max_aspect,score_threshold,green_threshold,
        boundary_threshold,gap_m,seed_inset_m,seed_area,context_m]
    if (not all(math.isfinite(v) for v in numbers) or resolution<=0 or max_cells<1 or min_area<=0 or max_area<min_area
            or not 0<=min_rect<=1 or max_aspect<1 or not 0<=score_threshold<=1 or not -1<=green_threshold<=2
            or boundary_threshold<=0 or gap_m<0 or seed_inset_m<=0 or seed_area<=0 or context_m<=0 or not 1<=max_parcels<=50000):
        raise ValueError("Invalid parcel analysis sizes, thresholds or limits.")
    if len(bands)!=3 or len(set(bands))!=3 or min(bands)<1:
        raise ValueError("Choose three distinct RGB band numbers.")
    if out.exists():
        raise ValueError("Use a new output directory.")
    mapping_classes=read_classes(classes)
    if farm_classes.strip():
        farm_ids=[int(v) for v in farm_classes.replace(","," ").split()]
        if set(farm_ids)-set(mapping_classes):
            raise ValueError("Farmland context IDs must exist in class_mapping.csv.")
    else:
        words=("水田","畑","農地","果樹園","牧草地","paddy","rice","cropland","farmland","agricultur","orchard","pasture")
        farm_ids=[code for code,item in mapping_classes.items() if any(w in item["class_name"].lower() for w in words)]
    with rasterio.open(classification) as src,rasterio.open(image) as photo,ExitStack() as resources:
        if src.count!=1 or src.dtypes[0]!="uint8" or src.nodata!=0 or not src.crs:
            raise ValueError("Use a semantic single-band uint8 classification with CRS and NoData=0.")
        if not photo.crs or max(bands)>photo.count:
            raise ValueError("Photo needs a CRS and the requested RGB bands.")
        crs,_,_,bounds=local_metric_geometry(src,Window(0,0,src.width,src.height))
        left,bottom,right,top=bounds
        requested_resolution=resolution
        resolution,width,height,requested_cells=plan_analysis_grid(bounds,resolution,max_cells,auto_resolution)
        adjusted=resolution!=requested_resolution
        print(f"Parcel grid plan: requested {requested_resolution:g} m / {requested_cells:,} cells; "
            f"using {resolution:g} m / {width*height:,} cells; limit {max_cells:,}.",flush=True)
        if adjusted:
            print(f"解析画素サイズを自動調整しました: {requested_resolution:g} m → {resolution:g} m。"
                "細い畦や植列は粗くなります。詳細を確認する場合は対象範囲を分割してください。",flush=True)
        affine=from_origin(left,top,resolution,resolution)
        labels_vrt=resources.enter_context(WarpedVRT(src,crs=crs,transform=affine,width=width,height=height,
            resampling=rasterio.enums.Resampling.nearest,nodata=0))
        photo_vrt=resources.enter_context(WarpedVRT(photo,crs=crs,transform=affine,width=width,height=height,
            dtype="float32",resampling=rasterio.enums.Resampling.bilinear,nodata=float("nan")))
        print(f"Parcel analysis: {width} x {height}, {resolution:g} m, {crs}; all semantic classes are eligible.",flush=True)
        semantic=labels_vrt.read(1)
        raw=photo_vrt.read(list(bands),masked=True)
        valid=(semantic>0)&~np.ma.getmaskarray(raw).any(axis=0)&np.isfinite(raw.data).all(axis=0)
        unknown=set(map(int,np.unique(semantic[semantic>0])))-set(mapping_classes)
        if unknown:
            raise ValueError(f"Classification has IDs absent from semantic class_mapping.csv: {sorted(unknown)}")
        if not valid.any():
            raise ValueError("Photo and classification have no overlapping valid pixels.")
        dtype=np.dtype(photo.dtypes[bands[0]-1])
        scale=rgb_max if rgb_max is not None else float(np.iinfo(dtype).max) if dtype.kind in "ui" else 1.
        if not math.isfinite(scale) or scale<=0:
            raise ValueError("RGB maximum must be finite and positive.")
        rgb=np.clip(np.nan_to_num(np.moveaxis(raw.filled(0),0,-1)/scale),0,1).astype("float32")
        del raw
        seed_analysis=None
        if parcels:
            geometries=[]
            source_attributes={}
            with fiona.open(parcels,**({"layer":parcel_layer} if parcel_layer else {})) as vector:
                vector_crs=vector.crs_wkt or vector.crs
                if not vector_crs:
                    raise ValueError("Input parcels need a CRS.")
                for feature in vector:
                    geom=validate_geometry(feature["geometry"])
                    geom=shape(transform_geom(vector_crs,crs,mapping(geom))).intersection(box(left,bottom,right,top))
                    if geom.geom_type=="GeometryCollection":
                        geom=unary_union([part for part in geom.geoms if part.geom_type in ("Polygon","MultiPolygon")])
                    if not geom.is_empty and geom.area>0:
                        if len(geometries)>=max_parcels:
                            raise ValueError("Input parcels exceed maximum parcel count.")
                        geometries.append(geom)
                        source_attributes[len(geometries)]=(str(feature.id),json.dumps(dict(feature["properties"]),ensure_ascii=False,default=str))
            if not geometries:
                raise ValueError("Input parcels do not overlap the classification.")
            coverage=rasterize([(mapping(g),1) for g in geometries],out_shape=(height,width),transform=affine,
                dtype="uint32",merge_alg=rasterio.enums.MergeAlg.add)
            if np.any(coverage>1):
                raise ValueError("Input parcels overlap on the analysis grid. Resolve overlapping parcels before analysis.")
            labels=rasterize([(mapping(g),i+1) for i,g in enumerate(geometries)],out_shape=(height,width),transform=affine,dtype="int32")
            labels[~valid]=0
            gradient=np.hypot(ndi.sobel(rgb.mean(axis=2),axis=1),ndi.sobel(rgb.mean(axis=2),axis=0))/8
            geometry_by_id={i+1:g for i,g in enumerate(geometries)}
        else:
            source_attributes={}
            seed_analysis={}
            labels,gradient=auto_regions(rgb,valid,resolution,boundary_threshold,gap_m,seed_inset_m,seed_area,max_parcels,
                auto_seed_area=auto_seed_area,diagnostics=seed_analysis)
            print("Region boundaries: converting regions to parcel geometries...",flush=True)
            pieces={}
            for geom,value in shapes(labels,mask=labels>0,transform=affine,connectivity=4):
                pieces.setdefault(int(value),[]).append(shape(geom))
            geometry_by_id={code:unary_union(parts) for code,parts in pieces.items()}
        slices=ndi.find_objects(labels)
        r,g,b=np.moveaxis(rgb,-1,0)
        exg=np.divide(2*g-r-b,r+g+b,out=np.zeros_like(r),where=r+g+b>0)
        green=exg>green_threshold
        gx=ndi.sobel(exg,axis=1)/8; gy=ndi.sobel(exg,axis=0)/8
        cut=ndi.binary_dilation(~valid)
        cut[[0,-1],:]=True; cut[:,[0,-1]]=True
        records=[]
        progress=Progress("Measure parcels",len(geometry_by_id))
        for completed,(code,geom) in enumerate(geometry_by_id.items(),1):
            sl=slices[code-1] if code<=len(slices) else None
            if sl is None:
                continue
            mask=labels[sl]==code
            if not mask.any():
                continue
            area,rect,aspect=shape_metrics(geom)
            green_fraction=float(green[sl][mask].mean())
            row_direction=directionality(gx[sl],gy[sl],mask)
            farm_context=context_fraction(geom,semantic,valid,farm_ids,affine,context_m)
            weights=.6+.2+.1+(.1 if farm_context is not None else 0)
            score=(.6*rect+.2*green_fraction+.1*row_direction+(.1*farm_context if farm_context is not None else 0))/weights
            edge_cut=bool(cut[sl][mask].any())
            counts=np.bincount(semantic[sl][mask],minlength=256)
            main=int(counts.argmax())
            fractions={str(i):round(float(counts[i]/mask.sum()),6) for i in np.flatnonzero(counts)}
            conditions=dict(area=min_area<=area<=max_area,rect=rect>=min_rect,aspect=aspect<=max_aspect,
                score=score>=score_threshold,not_clipped=not edge_cut)
            reason="; ".join(f"{key}={'ok' if ok else 'check'}" for key,ok in conditions.items())
            records.append(dict(geometry=mapping(geom),properties=dict(parcel_id=code,review=0,target_class="",
                candidate=int(all(conditions.values())),score=score,area_m2=area,rect=rect,aspect=aspect,
                green_frac=green_fraction,row_dir=row_direction,farm_ctx=farm_context,edge_cut=int(edge_cut),
                main_id=main,main_name=mapping_classes[main]["class_name"],class_mix=json.dumps(fractions),reason=reason,note="",
                source_id=source_attributes.get(code,("",""))[0],source_attr=source_attributes.get(code,("",""))[1],source_type="")))
            progress.update(completed)
        if not records:
            raise ValueError("No measurable parcels remain. Check boundaries, input parcels and valid image coverage.")
        out.mkdir(parents=True)
        target=out/"paddy_candidates.gpkg"
        write_parcels(target,records,crs)
        with rasterio.open(out/"parcel_ids.tif","w",driver="GTiff",width=width,height=height,count=1,
                dtype="int32",nodata=0,crs=crs,transform=affine,compress="deflate",tiled=True,
                blockxsize=256,blockysize=256,BIGTIFF="IF_SAFER") as dst:
            dst.write(labels,1)
        factor=min(1.,1600/max(width,height))
        pw,ph=max(1,round(width*factor)),max(1,round(height*factor))
        Image.fromarray(np.clip(rgb*255,0,255).astype("uint8")).resize((pw,ph),Image.Resampling.BILINEAR).save(out/"preview.png")
        info=dict(complete=True,classification=source_signature(classification,src),image=str(Path(image).resolve()),
            classes=str(Path(classes).resolve()),crs=crs.to_string(),resolution_m=resolution,width=width,height=height,
            requested_resolution_m=requested_resolution,resolution_adjusted=adjusted,auto_resolution=bool(auto_resolution),
            requested_grid_cells=requested_cells,analysis_grid_cells=width*height,max_cells=max_cells,
            seed_analysis=seed_analysis,
            provided_parcels=str(Path(parcels).resolve()) if parcels else None,parcel_layer=parcel_layer,
            count=len(records),suggested=sum(r["properties"]["candidate"] for r in records),review_codes={"0":"unreviewed","1":"accept","2":"reject"},
            method="provided_parcels" if parcels else "RGB boundary seeded watershed (no grid seeds)",
            parameters=dict(min_area=min_area,max_area=max_area,min_rect=min_rect,max_aspect=max_aspect,score_threshold=score_threshold,
                boundary_threshold=boundary_threshold,gap_m=gap_m,seed_inset_m=seed_inset_m,seed_area=seed_area,auto_seed_area=bool(auto_seed_area),
                green_threshold=green_threshold,context_m=context_m,farm_class_ids=farm_ids),
            score_definition="0.6*rect + 0.2*green_frac + 0.1*directional_coherence + 0.1*farmland_ring_fraction; normalize available weights",
            row_direction_note="Structure tensor directional coherence; a row-pattern cue, not verified rice-row detection. Resolution limits narrow rows.",
            preview="preview.png",preview_transform=list(affine*Affine.scale(width/pw,height/ph)),
            note="All semantic classes considered. Rule scores are not probabilities. Automatic regions are proposals, not cadastral boundaries. All review flags start at zero; no automatic adoption.")
        metadata_path(target).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
        (out/"paddy_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"Paddy proposals: {len(records):,} regions, {info['suggested']:,} suggested; all unreviewed. {target}",flush=True)
        return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","classification","classes","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--parcels",type=Path)
    p.add_argument("--parcel-layer")
    p.add_argument("--resolution",type=float,default=.5)
    p.add_argument("--auto-resolution",action="store_true",help="Increase analysis pixel size to fit the cell limit before reading imagery.")
    p.add_argument("--auto-seed-area",action="store_true",help="Limit image-derived seeds by area, thinning equal-size cutoff seeds deterministically if needed.")
    p.add_argument("--max-cells",type=int,default=12000000)
    for key,default in (("min-area",50.),("max-area",50000.),("min-rect",.7),("max-aspect",8.),("score-threshold",.55),
            ("green-threshold",.05),("boundary-threshold",.08),("gap-m",.5),("seed-inset-m",1.),("seed-area",10.),("context-m",20.)):
        p.add_argument("--"+key,type=float,default=default)
    p.add_argument("--farm-classes",default="")
    p.add_argument("--max-parcels",type=int,default=50000)
    p.add_argument("--bands",type=int,nargs=3,default=[1,2,3])
    p.add_argument("--rgb-max",type=float)
    extract_candidates(**vars(p.parse_args()))


if __name__=="__main__":
    main()
