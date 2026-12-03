"""Infer unreviewed road strips from nearby, approximately parallel road edges.

Edges alone do not encode their road-facing side. In particular a narrow island
can still look like a road: results remain proposals, never automatic decisions.
"""
import math
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union, polygonize
from shapely.strtree import STRtree
from shapely import set_precision


def line_parts(geom):
    if geom.geom_type in ('LineString', 'LinearRing'):
        yield geom
    elif hasattr(geom, 'geoms'):
        for part in geom.geoms:
            yield from line_parts(part)


def polygon_parts(geom):
    if geom.geom_type == 'Polygon':
        yield geom
    elif hasattr(geom, 'geoms'):
        for part in geom.geoms:
            yield from polygon_parts(part)


def road_strips(edges, max_width=30., min_width=1., angle_degrees=25., max_segments=500000,
                max_pairs=500000, progress=None, join_m=.05):
    """Pair overlapping projections, not the enclosed faces of the line network.

    Each quadrilateral follows both input edges. A connection crossing another
    edge is rejected, so it cannot skip an intervening boundary. Small junction
    gaps can be filled only when their perimeter is formed by strip ends rather
    than by the original edges (which would indicate an enclosed land block).
    """
    if not 0 < min_width < max_width or not 0 < angle_degrees < 45 or not 0<=join_m<=1:
        raise ValueError('Invalid road pairing width/angle limits.')
    segments = []
    # Shorten long straight segments for local pairing at curves/junctions.
    step = min(20., max_width)
    for geom in edges:
        for line in line_parts(geom):
            points = np.asarray(line.coords, dtype='float64')[:, :2]
            for a, b in zip(points[:-1], points[1:]):
                distance = float(np.linalg.norm(b-a))
                if distance < .05:
                    continue
                divisions = max(1, math.ceil(distance/step))
                if len(segments)+divisions > max_segments:
                    raise ValueError(f'Road edge segments exceed {max_segments:,}. Split the area for XML analysis.')
                for n in range(divisions):
                    segments.append(LineString([a+(b-a)*(n/divisions),a+(b-a)*((n+1)/divisions)]))
    info = dict(method='paired_road_edges',segments=len(segments),paired_strips=0,
        junction_gaps_filled=0,max_width_m=max_width,min_width_m=min_width,
        angle_limit_degrees=angle_degrees,join_m=join_m,requires_visual_review=True)
    if not segments:
        return [], info
    notify = progress or (lambda message: print(message,flush=True))
    notify(f'Road surfaces: pairing {len(segments):,} edge segments (width {min_width:g}–{max_width:g} m)...')
    coords = np.array([list(g.coords) for g in segments])
    delta = coords[:,1]-coords[:,0]
    lengths = np.linalg.norm(delta,axis=1)
    units = delta/lengths[:,None]
    cosine = math.cos(math.radians(angle_degrees))
    tree = STRtree(segments)
    strips = []
    for i, segment in enumerate(segments):
        nearby = tree.query(segment,predicate='dwithin',distance=max_width)
        nearby = nearby[nearby>i]
        if len(nearby):
            dots = units[nearby] @ units[i]
            nearby = nearby[np.abs(dots)>=cosine]
        if len(nearby):
            a = coords[i,0]; u = units[i]; normal = np.array([-u[1],u[0]])
            b = coords[nearby,0].copy(); c = coords[nearby,1].copy()
            reverse = (units[nearby] @ u)<0
            b[reverse],c[reverse] = c[reverse].copy(),b[reverse].copy()
            bx = (b-a) @ u; cx = (c-a) @ u
            by = (b-a) @ normal; cy = (c-a) @ normal
            low = np.maximum(0.,bx); high = np.minimum(lengths[i],cx)
            span = cx-bx
            ylow = by+(cy-by)*(low-bx)/span
            yhigh = by+(cy-by)*(high-bx)/span
            eligible = ((high-low)>=.1) & (ylow*yhigh>0) & (np.abs(ylow)>=min_width) & (np.abs(yhigh)>=min_width)
            eligible &= (np.abs(ylow)<=max_width) & (np.abs(yhigh)<=max_width)
            for n in np.flatnonzero(eligible):
                j = int(nearby[n])
                p = a+low[n]*u; q = a+high[n]*u
                r = q+yhigh[n]*normal; s = p+ylow[n]*normal
                start = (p+q)/2; end = (r+s)/2
                # Ignore the ends where this pair itself lies; any third line
                # through the interior makes this pairing unsupported.
                middle = LineString([start+.001*(end-start),end-.001*(end-start)])
                blockers = tree.query(middle,predicate='intersects')
                if any(int(k) not in (i,j) for k in blockers):
                    continue
                polygon = Polygon([p,q,r,s])
                if polygon.is_valid and polygon.area>.05:
                    # Remove sub-millimetre arithmetic seams between strips
                    # sharing a source vertex; otherwise union leaves tiny gaps.
                    strips.append(set_precision(polygon,.001))
                    if len(strips)>max_pairs:
                        raise ValueError(f'Road edge pairs exceed {max_pairs:,}. Split the XML analysis area.')
        if (i+1)%5000==0:
            notify(f'Road surfaces: {i+1:,}/{len(segments):,} segments; {len(strips):,} supported strips')
    info['paired_strips'] = len(strips)
    if not strips:
        return [],info
    notify(f'Road surfaces: merging {len(strips):,} paired strips...')
    surface = unary_union(strips)
    components = list(polygon_parts(surface))
    component_tree = STRtree(components)
    # Polygonizing is used only for small holes BETWEEN supported strips, never
    # to label all enclosed source-edge faces as roads.
    gaps = []
    original = unary_union(edges)
    source_band = original.buffer(.15)
    for face in polygonize(unary_union(surface.boundary)):
        if surface.covers(face.representative_point()) or face.area>2*max_width**2:
            continue
        contact = component_tree.query(face,predicate='touches')
        if len(contact)<3:
            continue
        edge_fraction = face.boundary.intersection(source_band).length/face.length
        if edge_fraction<=.25:
            gaps.append(face)
    if gaps:
        surface = unary_union([surface,*gaps])
    if join_m:
        # Close tiny projection seams. This is deliberately much smaller than
        # a road width; it cannot fill a whole street block. User can disable it.
        surface=surface.buffer(join_m,join_style=2).buffer(-join_m,join_style=2)
    info['junction_gaps_filled'] = len(gaps)
    result = list(polygon_parts(surface))
    notify(f'Road surfaces: {len(result):,} connected candidates; {len(gaps):,} junction gaps filled. All unreviewed.')
    return result,info
