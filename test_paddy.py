"""Parcel geometry, all-class proposals, explicit adoption and safe integration."""
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.affinity import rotate
from shapely.geometry import box,mapping,shape

from paddy_candidates import extract_candidates,shape_metrics,auto_regions,plan_analysis_grid,select_region_seeds
from paddy_common import read_parcels,save_review,write_parcels,load_metadata
from paddy_merge import merge_paddy


def fixture(root):
    affine=from_origin(380000,3950000,1,1)
    image=root/"photo.tif"; base=root/"classified.tif"; names=root/"classes.csv"; parcels=root/"fields.gpkg"
    data=np.ones((100,160),"uint8")
    data[:,80:]=3
    data[20:50,40:65]=7
    data[30:33,30:33]=0
    data[:2]=data[-2:]=0
    data[:,:2]=data[:,-2:]=0
    rgb=np.full((3,100,160),70,"uint8")
    rgb[:,20:50,20:65]=np.array([40,150,50])[:,None,None]
    rgb[:,20:50,90:135]=np.array([80,110,75])[:,None,None]
    for path,arr in ((base,data[None]),(image,rgb)):
        with rasterio.open(path,"w",driver="GTiff",width=160,height=100,count=len(arr),dtype="uint8",
                crs="EPSG:32654",transform=affine,nodata=0) as dst:
            dst.write(arr)
    names.write_text("class_id,class_name,color_hex\n1,水域,#3388EE\n3,樹林,#228833\n7,農地,#AA9933\n",encoding="utf-8-sig")
    geometries=[box(380020,3949950,380065,3949980),box(380090,3949950,380135,3949980)]
    with fiona.open(parcels,"w",driver="GPKG",layer="fields",schema=dict(geometry="Polygon",properties={"field":"int"}),crs="EPSG:32654") as dst:
        for i,g in enumerate(geometries):
            dst.write(dict(geometry=mapping(g),properties=dict(field=i+1)))
    return image,base,names,parcels,data


def proposals(root):
    image,base,names,parcels,data=fixture(root)
    out=root/"candidates"
    info=extract_candidates(image,base,names,out,parcels=parcels,resolution=1)
    return image,base,names,out/"paddy_candidates.gpkg",data,info


class PaddyTests(unittest.TestCase):
    def test_seed_budget_for_reported_scale_ties_and_strict_mode(self):
        sizes=np.array([0]+[1]*100000+[2]*30000+[5]*8959,dtype="int64")
        keep,info=select_region_seeds(sizes,4,10,50000,True)
        self.assertEqual(info["seed_count_before"],138959)
        self.assertEqual(info["seed_count_after"],50000)
        self.assertEqual(info["seed_count_removed"],88959)
        self.assertTrue(info["tie_thinning"])
        self.assertFalse(keep[0])
        self.assertTrue(keep[100001:].all())  # All larger seeds retained.
        np.testing.assert_array_equal(keep,select_region_seeds(sizes,4,10,50000,True)[0])
        kept_small=np.flatnonzero(keep[1:100001])
        self.assertEqual(kept_small[0],0)
        self.assertEqual(kept_small[-1],99999)  # Tie selection spans the scan order.
        unchanged,details=select_region_seeds(np.array([0,1,2,3]),4,32,5,True)
        np.testing.assert_array_equal(unchanged,[False,False,True,True])
        self.assertFalse(details["adjusted"])
        self.assertEqual(details["effective_seed_area_m2"],32)
        filtered,details=select_region_seeds(np.array([0,1,1,2,2,3]),4,10,3,True)
        np.testing.assert_array_equal(filtered,[False,False,False,True,True,True])
        self.assertEqual(details["effective_seed_area_m2"],32)
        self.assertFalse(details["tie_thinning"])
        with self.assertRaisesRegex(ValueError,"one analysis pixel is 16 m2"):
            select_region_seeds(sizes,4,10,50000,False)
        with self.assertRaisesRegex(ValueError,"No region seeds"):
            select_region_seeds(np.array([0,1,2]),4,100,5,True)

    def test_seed_adjustment_watershed_and_isolated_coverage_diagnostics(self):
        # Six disconnected valid patches with identical seeds; retained seeds remain
        # at their original locations, and omitted patches are reported explicitly.
        rgb=np.full((30,80,3),.3,"float32")
        valid=np.zeros((30,80),bool)
        for col in range(6):
            valid[10:15,col*12+2:col*12+7]=True
        details={}
        labels,_=auto_regions(rgb,valid,4,.08,0,1,10,3,auto_seed_area=True,diagnostics=details)
        self.assertEqual(set(np.unique(labels)),{0,1,2,3})
        self.assertEqual(details["seed_count_before"],6)
        self.assertEqual(details["seed_count_after"],3)
        self.assertEqual(details["unassigned_valid_pixels"],75)
        self.assertEqual(details["valid_pixels"],150)
        self.assertFalse(labels[~valid].any())
        self.assertTrue(details["tie_thinning"])
        # Uniform connected imagery still has one seed; no new grid seeds appear.
        labels,_=auto_regions(rgb,np.ones(valid.shape,bool),4,.08,0,1,10,3,auto_seed_area=True)
        self.assertEqual(len(np.unique(labels)),1)

    def test_seed_adjustment_saved_metadata_and_unreviewed_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,parcels,data=fixture(root)
            digest=hashlib.sha256(base.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,"Too many region seeds"):
                extract_candidates(image,base,names,root/"strict",resolution=1,max_parcels=2)
            self.assertFalse((root/"strict").exists())
            info=extract_candidates(image,base,names,root/"auto",resolution=1,max_parcels=2,auto_seed_area=True)
            self.assertTrue(info["seed_analysis"]["adjusted"])
            self.assertGreater(info["seed_analysis"]["seed_count_before"],2)
            self.assertLessEqual(info["count"],2)
            saved=load_metadata(root/"auto/paddy_candidates.gpkg")
            self.assertEqual(saved["seed_analysis"],info["seed_analysis"])
            self.assertTrue(all(r["properties"]["review"]==0 for r in read_parcels(root/"auto/paddy_candidates.gpkg")[0]))
            self.assertEqual(digest,hashlib.sha256(base.read_bytes()).hexdigest())
            # Supplied GIS boundaries are NEVER discarded to satisfy this option.
            with self.assertRaisesRegex(ValueError,"Input parcels exceed"):
                extract_candidates(image,base,names,root/"provided",parcels=parcels,resolution=1,max_parcels=1,auto_seed_area=True)

    def test_large_grid_planning_before_allocation_and_strict_mode_hint(self):
        # Approximately the reported 762-million-cell extent, without allocating it.
        bounds=(380000,3940000,399000,3950025)
        actual,width,height,requested=plan_analysis_grid(bounds,.5,12000000,True)
        self.assertEqual(requested,761900000)
        self.assertGreaterEqual(actual,3.98)
        self.assertLessEqual(actual,4.1)
        self.assertLessEqual(width*height,12000000)
        self.assertEqual(plan_analysis_grid((0,0,100,100),1,12000000,True),(1,100,100,10000))
        # A square-root area estimate alone fails for narrow grids and rounding.
        for bounds,limit in (((0,0,1,10000),30),((0,0,17,23),1),((0,0,17,23),7)):
            size,w,h,_=plan_analysis_grid(bounds,.5,limit,True)
            self.assertGreaterEqual(size,.5)
            self.assertLessEqual(w*h,limit)
        with self.assertRaisesRegex(ValueError,"Set analysis pixel size to .* m or larger"):
            plan_analysis_grid((0,0,100,100),.5,1000,False)

    def test_auto_resolution_records_actual_grid_and_keeps_source_and_merge_resolution(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,parcels,data=fixture(root)
            digest=hashlib.sha256(base.read_bytes()).hexdigest()
            info=extract_candidates(image,base,names,root/"auto_size",parcels=parcels,
                resolution=.5,max_cells=1000,auto_resolution=True)
            self.assertTrue(info["resolution_adjusted"])
            self.assertEqual(info["requested_resolution_m"],.5)
            self.assertEqual(info["requested_grid_cells"],64000)
            self.assertLessEqual(info["analysis_grid_cells"],1000)
            self.assertGreaterEqual(info["resolution_m"],4)
            with rasterio.open(root/"auto_size/parcel_ids.tif") as src:
                self.assertEqual(src.width*src.height,info["analysis_grid_cells"])
                self.assertEqual(src.res,(info["resolution_m"],)*2)
            candidate=root/"auto_size/paddy_candidates.gpkg"
            rows,crs,schema=read_parcels(candidate)
            rows[0]["properties"].update(review=1,target_class="畑")
            save_review(candidate,root/"reviewed.gpkg",rows,crs,schema)
            merge_paddy(base,names,root/"reviewed.gpkg",root/"merged")
            with rasterio.open(root/"merged/vegetation_with_paddy.tif") as src:
                self.assertEqual(src.shape,data.shape)
                self.assertEqual(src.res,(1,1))
                np.testing.assert_array_equal(src.read(1)==0,data==0)
            self.assertEqual(digest,hashlib.sha256(base.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError,"enable automatic resolution adjustment"):
                extract_candidates(image,base,names,root/"strict",resolution=.5,max_cells=1000)
            self.assertFalse((root/"strict").exists())

    def test_multiple_assigned_classes_and_reused_existing_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,candidates,data,info=proposals(root)
            rows,crs,schema=read_parcels(candidates)
            for row,name in zip(rows,("畑","果樹園")):
                row["properties"].update(review=1,target_class=name)
            reviewed=root/"reviewed.gpkg"
            save_review(candidates,reviewed,rows,crs,schema)
            digest=hashlib.sha256(base.read_bytes()).hexdigest()
            for raster_format,vector_format in (("tif","gpkg"),("png","geojson"),("tif","shp")):
                out=root/f"multi_{vector_format}"
                report=merge_paddy(base,names,reviewed,out,raster_format=raster_format,vector_format=vector_format)
                self.assertEqual(report["applied_classes"],{"畑":2,"果樹園":4})
                expected=data.copy()
                for row,code in zip(rows,(2,4)):
                    mask=rasterize([(row["geometry"],1)],out_shape=data.shape,transform=from_origin(380000,3950000,1,1)).astype(bool)&(data!=0)
                    expected[mask]=code
                with rasterio.open(out/f"vegetation_with_paddy.{raster_format}") as src:
                    np.testing.assert_array_equal(src.read(1),expected)
                with fiona.open(out/f"vegetation_with_paddy.{vector_format}") as src:
                    output_names={f["properties"]["class_name"] for f in src}
                self.assertTrue({"畑","果樹園"}<=output_names)
                saved=read_parcels(out/"adopted_parcels.gpkg")[0]
                self.assertEqual([r["properties"]["target_class"] for r in saved],["畑","果樹園"])
            self.assertEqual(digest,hashlib.sha256(base.read_bytes()).hexdigest())
            rows[0]["properties"]["target_class"]="樹林"
            rows[1]["properties"]["target_class"]=""  # Uses configurable fallback.
            save_review(candidates,root/"reuse.gpkg",rows,crs,schema)
            report=merge_paddy(base,names,root/"reuse.gpkg",root/"reuse",paddy_name="牧草地")
            self.assertEqual(report["applied_classes"],{"樹林":3,"牧草地":2})

    def test_legacy_review_and_overlapping_class_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            _,base,names,candidates,_,_=proposals(root)
            rows,crs,schema=read_parcels(candidates)
            del schema["properties"]["target_class"]
            for row in rows:
                row["properties"].pop("target_class")
            legacy=root/"legacy.gpkg"
            write_parcels(legacy,rows,crs,schema)
            rows,crs,schema=read_parcels(legacy)
            self.assertEqual([r["properties"]["target_class"] for r in rows],["",""])
            self.assertIn("target_class",schema["properties"])
            for row,name in zip(rows,("水田","茶畑")):
                row["properties"].update(review=1,target_class=name)
            rows[1]["geometry"]=rows[0]["geometry"]
            save_review(legacy,root/"conflict.gpkg",rows,crs,schema)
            with self.assertRaisesRegex(ValueError,"different target classes overlap"):
                merge_paddy(base,names,root/"conflict.gpkg",root/"conflict")
            self.assertTrue((root/"conflict/parcel_conflicts.csv").exists())
            self.assertFalse((root/"conflict/vegetation_with_paddy.tif").exists())
            # Capacity is checked for ALL requested classes before any output.
            names.write_text("class_id,class_name\n"+"".join(f"{i},class{i}\n" for i in range(1,256)),encoding="utf-8-sig")
            rows[1]["geometry"]=mapping(box(380090,3949950,380135,3949980))
            save_review(legacy,root/"capacity.gpkg",rows,crs,schema)
            with self.assertRaisesRegex(ValueError,"No free"):
                merge_paddy(base,names,root/"capacity.gpkg",root/"capacity")
            self.assertFalse((root/"capacity").exists())

    def test_gui_filtered_batch_assignment_confirmation_undo_and_persistence(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication,QMessageBox
        from PySide6.QtCore import Qt
        from paddy_review import PaddyReview,ParcelConditions
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            _,_,_,candidates,_,_=proposals(root)
            dialog=PaddyReview(candidates)
            dialog.show();app.processEvents()
            dialog.select_source_row(1)
            dialog.class_box.setCurrentText("果樹園")
            dialog.assign_rows(dialog.selected_rows())
            self.assertEqual(dialog.records[1]["properties"]["target_class"],"果樹園")
            dialog.set_conditions(dict(main_name=dialog.records[0]["properties"]["main_name"],review=0,score=.1,min_area=1000,max_area=2000))
            self.assertEqual(dialog.proxy.rowCount(),1)
            self.assertTrue(dialog.items[0].isVisible())
            self.assertFalse(dialog.items[1].isVisible())
            dialog.class_box.setCurrentText("茶畑")
            with patch("paddy_review.QMessageBox.question",return_value=QMessageBox.StandardButton.No):
                dialog.assign_visible_pending()
            self.assertEqual(dialog.records[0]["properties"]["review"],0)
            with patch("paddy_review.QMessageBox.question",return_value=QMessageBox.StandardButton.Yes):
                dialog.assign_visible_pending()
            self.assertEqual(dialog.records[0]["properties"]["target_class"],"茶畑")
            self.assertEqual(dialog.proxy.rowCount(),0)  # Pending-only filter updates immediately.
            self.assertFalse(dialog.items[0].isVisible())
            self.assertEqual(dialog.records[1]["properties"]["target_class"],"果樹園")
            dialog.undo_batch()
            self.assertEqual(dialog.records[0]["properties"]["review"],0)
            self.assertEqual(dialog.records[0]["properties"]["target_class"],"")
            self.assertEqual(dialog.proxy.rowCount(),1)
            self.assertTrue(dialog.items[0].isVisible())
            # Saved decisions are never overwritten by the visible-pending helper.
            dialog.clear_conditions()
            with patch("paddy_review.QMessageBox.question",return_value=QMessageBox.StandardButton.Yes):
                dialog.assign_visible_pending()
            self.assertEqual(dialog.records[1]["properties"]["target_class"],"果樹園")
            dialog.set_conditions(dict(exclude_edge=True))
            self.assertEqual(dialog.proxy.rowCount(),1)
            dialog.set_conditions(dict(farm_ctx=.1))
            self.assertEqual(dialog.proxy.rowCount(),0)  # No farmland within the external ring.
            conditions=ParcelConditions({},dialog.records,dialog)
            conditions.controls["min_area"].setValue(500)
            conditions.reset()
            self.assertEqual(conditions.values()["min_area"],0)
            self.assertEqual(conditions.values()["max_area"],1e9)
            conditions.close()
            dialog.save_to(root/"saved.gpkg")
            rows=read_parcels(root/"saved.gpkg")[0]
            self.assertEqual([r["properties"]["target_class"] for r in rows],["茶畑","果樹園"])
            self.assertEqual([r["properties"]["review"] for r in rows],[1,1])
            self.assertEqual(read_parcels(candidates)[0][0]["properties"]["review"],0)
            dialog.close()

    def test_rotated_rectangle_metrics(self):
        area,rect,aspect=shape_metrics(rotate(box(0,0,10,20),37))
        self.assertAlmostEqual(area,200)
        self.assertAlmostEqual(rect,1)
        self.assertAlmostEqual(aspect,2)

    def test_all_classes_mixed_parcel_initially_unreviewed_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,candidates,data,info=proposals(root)
            rows,crs,schema=read_parcels(candidates)
            self.assertEqual(len(rows),2)
            self.assertEqual([r["properties"]["review"] for r in rows],[0,0])
            self.assertEqual(rows[1]["properties"]["main_id"],3)  # Non-water class is included.
            self.assertEqual(set(json.loads(rows[0]["properties"]["class_mix"])),{"1","7"})
            self.assertGreater(rows[0]["properties"]["green_frac"],.9)
            self.assertEqual(rows[0]["properties"]["edge_cut"],1)  # Touches an internal NoData hole.
            self.assertEqual(info["method"],"provided_parcels")
            digest=hashlib.sha256(base.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,"No adopted"):
                merge_paddy(base,names,candidates,root/"not_adopted")
            self.assertFalse((root/"not_adopted").exists())
            self.assertEqual(digest,hashlib.sha256(base.read_bytes()).hexdigest())

    def test_only_adopted_geometry_changes_ids_nodata_and_all_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,candidates,data,info=proposals(root)
            rows,crs,schema=read_parcels(candidates)
            rows[0]["properties"]["review"]=1
            rows[1]["properties"]["review"]=2
            # Review geometry can be edited/reprojected externally; merge uses its actual shape.
            original_geometry=rows[0]["geometry"]
            for row in rows:
                row["geometry"]=transform_geom(crs,"EPSG:4326",row["geometry"])
            reviewed=root/"reviewed.gpkg"
            save_review(candidates,reviewed,rows,"EPSG:4326",schema)
            digest=hashlib.sha256(base.read_bytes()).hexdigest()
            selected=rasterize([(original_geometry,1)],out_shape=data.shape,transform=from_origin(380000,3950000,1,1)).astype(bool)&(data!=0)
            expected=data.copy(); expected[selected]=2  # Lowest unused ID, original 1/3/7 preserved.
            for raster_format,vector_format in (("tif","gpkg"),("png","geojson"),("tif","shp")):
                output=root/f"merged_{vector_format}"
                report=merge_paddy(base,names,reviewed,output,raster_format=raster_format,vector_format=vector_format)
                self.assertTrue(report["complete"])
                self.assertEqual(report["accepted_parcels"],1)
                with rasterio.open(output/f"vegetation_with_paddy.{raster_format}") as src:
                    np.testing.assert_array_equal(src.read(1),expected)
                    self.assertEqual(src.crs.to_epsg(),32654)
                with fiona.open(output/f"vegetation_with_paddy.{vector_format}") as src:
                    self.assertEqual({int(f["properties"]["class_id"]) for f in src},set(map(int,np.unique(expected)))-{0})
                with (output/"class_mapping.csv").open(encoding="utf-8-sig",newline="") as stream:
                    mapping_rows={int(r["class_id"]):r for r in csv.DictReader(stream)}
                self.assertEqual(mapping_rows[2]["class_name"],"水田")
                self.assertEqual(int(mapping_rows[2]["pixel_count"]),int(selected.sum()))
                self.assertNotIn(7,mapping_rows)  # Main training mapping contains only present classes.
                with (output/"class_mapping_all.csv").open(encoding="utf-8-sig",newline="") as stream:
                    self.assertIn(7,{int(r["class_id"]) for r in csv.DictReader(stream)})
            self.assertEqual(digest,hashlib.sha256(base.read_bytes()).hexdigest())
            original,_,_=read_parcels(candidates)
            self.assertEqual(original[0]["properties"]["review"],0)

    def test_existing_paddy_id_reused_and_mismatched_base_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,candidates,data,info=proposals(root)
            rows,crs,schema=read_parcels(candidates)
            rows[1]["properties"]["review"]=1
            reviewed=root/"reviewed.gpkg"
            save_review(candidates,reviewed,rows,crs,schema)
            names.write_text(names.read_text(encoding="utf-8-sig")+"9,水田,#00AA22\n",encoding="utf-8-sig")
            report=merge_paddy(base,names,reviewed,root/"merged")
            self.assertEqual(report["paddy_class_id"],9)
            shifted=root/"shifted.tif"
            with rasterio.open(base) as src:
                profile=src.profile
                profile["transform"]=from_origin(380100,3950100,1,1)
                with rasterio.open(shifted,"w",**profile) as dst:
                    dst.write(src.read())
            with self.assertRaisesRegex(ValueError,"grid differs"):
                merge_paddy(shifted,names,reviewed,root/"bad_grid")
            with rasterio.open(base,"r+") as dst:
                dst.update_tags(changed="yes")
            with self.assertRaisesRegex(ValueError,"changed after"):
                merge_paddy(base,names,reviewed,root/"stale")

    def test_image_boundaries_produce_regions_without_grid_rectangles(self):
        rgb=np.full((100,160,3),.2,"float32")
        rgb[20:60,20:65]=[.1,.7,.1]
        rgb[20:60,90:135]=[.7,.1,.1]
        labels,gradient=auto_regions(rgb,np.ones((100,160),bool),1,.08,0,1,10,1000)
        self.assertNotEqual(labels[35,35],labels[35,110])
        self.assertGreater(labels[35,35],0)
        uniform,_=auto_regions(np.full_like(rgb,.3),np.ones((100,160),bool),1,.08,0,1,10,1000)
        self.assertEqual(len(np.unique(uniform)),1)

    def test_extraction_automatic_and_limits_and_overlapping_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,parcels,data=fixture(root)
            info=extract_candidates(image,base,names,root/"auto",resolution=1)
            self.assertGreaterEqual(info["count"],2)
            self.assertTrue((root/"auto/preview.png").exists())
            with self.assertRaisesRegex(ValueError,"analysis grid"):
                extract_candidates(image,base,names,root/"too_big",resolution=.1,max_cells=10)
            self.assertFalse((root/"too_big").exists())
            with fiona.open(parcels,"a",layer="fields") as dst:
                dst.write(dict(geometry=mapping(box(380025,3949955,380060,3949975)),properties=dict(field=3)))
            with self.assertRaisesRegex(ValueError,"overlap"):
                extract_candidates(image,base,names,root/"overlap",parcels=parcels,resolution=1)

    def test_gui_review_changes_only_flags_preserves_records_and_cancel(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication,QMessageBox
        from gui_i18n import Language
        from paddy_review import PaddyReview
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image,base,names,candidates,data,info=proposals(root)
            dialog=PaddyReview(candidates)
            original=json.dumps(dialog.records[0]["geometry"],sort_keys=True)
            dialog.show(); app.processEvents()
            dialog.filter_box.setChecked(True)
            self.assertFalse(dialog.items[0].isVisible())
            self.assertTrue(dialog.items[1].isVisible())
            self.assertFalse(dialog.dirty)
            dialog.filter_box.setChecked(False)
            dialog.select_source_row(0)
            dialog.set_selected(1)
            self.assertEqual(dialog.records[0]["properties"]["review"],1)
            self.assertEqual(json.dumps(dialog.records[0]["geometry"],sort_keys=True),original)
            with patch("paddy_review.QMessageBox.question",return_value=QMessageBox.StandardButton.No):
                dialog.reject()
            self.assertTrue(dialog.isVisible())
            output=root/"saved.gpkg"
            with patch("paddy_review.QFileDialog.getSaveFileName",return_value=(str(output),"")):
                dialog.save()
            self.assertEqual(dialog.saved_path,output)
            saved,_,_=read_parcels(output)
            self.assertEqual(saved[0]["properties"]["review"],1)
            self.assertEqual(read_parcels(candidates)[0][0]["properties"]["review"],0)
            preview=Path(load_metadata(output)["preview"])
            self.assertTrue((preview if preview.is_absolute() else output.parent/preview).is_file())
            dialog.close()


if __name__=="__main__":
    unittest.main()
