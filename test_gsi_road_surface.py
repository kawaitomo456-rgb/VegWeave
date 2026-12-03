"""Road-side regressions: broad enclosed land must not become road polygons."""
import unittest
from shapely.geometry import LineString,box
from shapely.ops import unary_union
from gsi_road_surface import road_strips


class RoadSurfaceTests(unittest.TestCase):
    def infer(self,edges,width=30):
        rows,info=road_strips(edges,max_width=width,progress=lambda _:None)
        return unary_union(rows),info

    def test_two_open_opposing_edges_make_the_road_between_them(self):
        surface,info=self.infer([LineString([(0,0),(100,0)]),LineString([(0,8),(100,8)])])
        self.assertAlmostEqual(surface.area,800)
        self.assertTrue(surface.covers(box(10,1,90,7)))
        self.assertEqual(info['method'],'paired_road_edges')

    def test_broad_enclosed_land_is_not_a_road(self):
        surface,_=self.infer([box(0,0,100,100).exterior])
        self.assertTrue(surface.is_empty)

    def test_roads_between_four_land_blocks_and_not_inside_blocks(self):
        blocks=[box(x,y,x+80,y+80) for x in (0,90) for y in (0,90)]
        surface,info=self.infer([b.exterior for b in blocks],width=15)
        for block in blocks:
            self.assertLess(surface.intersection(block.buffer(-.1)).area,1e-6)
        self.assertTrue(surface.covers(box(81,10,89,70)))
        self.assertTrue(surface.covers(box(10,81,70,89)))
        self.assertTrue(surface.covers(box(81,81,89,89)))
        self.assertGreaterEqual(info['junction_gaps_filled'],1)

    def test_no_road_for_single_edge_or_nonparallel_edges(self):
        for edges in ([LineString([(0,0),(100,0)])],
                [LineString([(0,0),(100,0)]),LineString([(50,-100),(50,100)])]):
            surface,_=self.infer(edges)
            self.assertTrue(surface.is_empty)

    def test_intervening_edge_prevents_skipping_to_distant_edge(self):
        edges=[LineString([(0,y),(100,y)]) for y in (0,10,20)]
        surface,info=self.infer(edges,width=30)
        # Two adjacent pairs only, never a direct 0-to-20 strip.
        self.assertEqual(info['paired_strips'],10)
        self.assertAlmostEqual(surface.area,2000)

    def test_maximum_spacing_is_respected_and_can_be_changed(self):
        edges=[LineString([(0,0),(100,0)]),LineString([(0,20),(100,20)])]
        self.assertTrue(self.infer(edges,width=15)[0].is_empty)
        self.assertAlmostEqual(self.infer(edges,width=25)[0].area,2000)

    def test_curved_symmetric_edges_and_reversed_direction(self):
        a=LineString([(0,0),(20,0),(40,2),(60,5)])
        b=LineString([(60,13),(40,10),(20,8),(0,8)])
        surface,_=self.infer([a,b],width=12)
        self.assertGreater(surface.area,430)
        self.assertLess(surface.area,500)

    def test_segment_and_pair_limits_stop_without_silent_discard(self):
        edges=[LineString([(0,0),(100,0)]),LineString([(0,8),(100,8)])]
        with self.assertRaisesRegex(ValueError,'segments exceed'):
            road_strips(edges,max_segments=2)
        with self.assertRaisesRegex(ValueError,'pairs exceed'):
            road_strips(edges,max_pairs=2)


if __name__=='__main__':
    unittest.main()
