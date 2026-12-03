"""Conflict diagnostics: every pair, metre-based area, geometry and safe stop."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import fiona
from rasterio.warp import transform_geom
from shapely.geometry import box,mapping,shape

from parcel_conflicts import write_conflict_report,HEADERS
from paddy_common import read_parcels,save_review
from paddy_merge import merge_paddy
from test_paddy import proposals


def record(code,geometry,name,source=""):
    return dict(geometry=mapping(geometry),properties=dict(parcel_id=code,target_class=name,source_id=source))


class ConflictTests(unittest.TestCase):
    def test_all_pairs_csv_layers_and_participant_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/"reports"
            rows=[record(23,box(380000,3950000,380020,3950020),"水田","public-a"),
                record(9,box(380010,3950000,380030,3950020),"畑","public-b"),
                record(31,box(380015,3950005,380025,3950015),"果樹園","public-c")]
            info=write_conflict_report(rows,"EPSG:32654","EPSG:32654",out)
            self.assertEqual(info["reported_conflict_pairs"],3)
            self.assertEqual(info["conflicting_parcels"],3)
            self.assertTrue(info["conflict_scan_complete"])
            self.assertFalse(info["integration_started"])
            self.assertTrue((out/"parcel_conflicts.csv").read_bytes().startswith(b"\xef\xbb\xbf"))
            with (out/"parcel_conflicts.csv").open(encoding="utf-8-sig",newline="") as stream:
                reader=csv.DictReader(stream)
                pairs=list(reader)
                self.assertEqual(tuple(reader.fieldnames),HEADERS)
            self.assertEqual({(int(r["区画ID_A"]),int(r["区画ID_B"])) for r in pairs},{(9,23),(23,31),(9,31)})
            self.assertEqual({round(float(r["重複面積_m2"])) for r in pairs},{50,100,200})
            self.assertEqual(set(fiona.listlayers(out/"parcel_conflicts.gpkg")),{"overlaps","parcels"})
            with fiona.open(out/"parcel_conflicts.gpkg",layer="overlaps") as src:
                self.assertEqual(len(src),3)
                for feature in src:
                    self.assertAlmostEqual(shape(feature["geometry"]).area,feature["properties"]["overlap_m2"])
            with fiona.open(out/"parcel_conflicts.gpkg",layer="parcels") as src:
                self.assertEqual({f["properties"]["conflicts"] for f in src},{2})
            self.assertAlmostEqual(info["pairwise_overlap_area_sum_m2"],350)

    def test_geographic_area_is_square_metres_and_report_limit_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rows=[record(i,box(380000,3950000,380010,3950010),name)
                for i,name in ((1,"水田"),(2,"畑"),(3,"茶畑"))]
            for row in rows:
                row["geometry"]=transform_geom("EPSG:32654","EPSG:4326",row["geometry"])
            info=write_conflict_report(rows,"EPSG:4326","EPSG:32654",root/"geographic",max_pairs=2)
            self.assertEqual(info["reported_conflict_pairs"],2)
            self.assertFalse(info["conflict_scan_complete"])
            self.assertEqual(info["detected_pairs_at_least"],3)
            self.assertAlmostEqual(info["pairwise_overlap_area_sum_m2"],200,places=3)
            with fiona.open(root/"geographic/parcel_conflicts.gpkg",layer="overlaps") as src:
                self.assertEqual(src.crs.to_epsg(),4326)
                self.assertAlmostEqual(next(iter(src))["properties"]["overlap_m2"],100,places=3)

    def test_same_class_and_boundary_touches_do_not_create_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rows=[record(1,box(0,0,10,10),"水田"),record(2,box(5,0,15,10),"水田"),record(3,box(15,0,20,10),"畑")]
            self.assertIsNone(write_conflict_report(rows,"EPSG:32654","EPSG:32654",root/"clear"))
            self.assertFalse((root/"clear").exists())

    def test_merge_reports_resolved_fallback_without_writing_classification(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            _,base,classes,candidates,_,_=proposals(root)
            rows,crs,schema=read_parcels(candidates)
            rows[0]["properties"].update(review=1,target_class="",source_id="public-one")
            rows[1]["properties"].update(review=1,target_class="畑",source_id="public-two")
            rows[1]["geometry"]=rows[0]["geometry"]
            reviewed=root/"reviewed.gpkg"
            save_review(candidates,reviewed,rows,crs,schema)
            before={path:hashlib.sha256(path.read_bytes()).hexdigest() for path in (base,reviewed)}
            with self.assertRaisesRegex(ValueError,"parcel_conflicts.csv"):
                merge_paddy(base,classes,reviewed,root/"failed",paddy_name="農地")
            with (root/"failed/parcel_conflicts.csv").open(encoding="utf-8-sig",newline="") as stream:
                pair=next(csv.DictReader(stream))
            self.assertEqual({pair["クラス名_A"],pair["クラス名_B"]},{"農地","畑"})
            self.assertAlmostEqual(float(pair["重複面積_m2"]),1350)
            info=json.loads((root/"failed/paddy_merge_info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["status"],"conflicting_adopted_parcels")
            self.assertFalse(info["complete"])
            self.assertFalse((root/"failed/vegetation_with_paddy.tif").exists())
            for path,digest in before.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)
            # Resolving the decision succeeds in a new output folder.
            rows[1]["properties"]["review"]=2
            save_review(candidates,root/"fixed.gpkg",rows,crs,schema)
            report=merge_paddy(base,classes,root/"fixed.gpkg",root/"fixed",paddy_name="農地")
            self.assertTrue(report["complete"])
            self.assertFalse((root/"fixed/parcel_conflicts.csv").exists())


if __name__=="__main__":
    unittest.main()
