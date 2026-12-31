"""Deterministic, surface-following water proxies (not a fluid solver).

All routing is in world coordinates. Box intersections use oriented footprints,
so a rotated sink or cabinet does not move the spill into its interior.
"""
import math


def footprint_interval(origin, direction, box):
    c, s = math.cos(box['yaw']), math.sin(box['yaw'])
    dx, dy = origin[0]-box['center'][0], origin[1]-box['center'][1]
    p = (c*dx+s*dy, -s*dx+c*dy)
    v = (c*direction[0]+s*direction[1], -s*direction[0]+c*direction[1])
    lo, hi = -math.inf, math.inf
    for i in (0, 1):
        half = box['size'][i]/2 + .004
        if abs(v[i]) < 1e-9:
            if abs(p[i]) > half:
                return None
        else:
            a, b = (-half-p[i])/v[i], (half-p[i])/v[i]
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    return (lo, hi) if hi >= max(lo, 0.) else None


def runoff_path(start, direction, floor_z, boxes):
    """Descend to surfaces below the lip, then run to their outside edge."""
    r, z = 0., start[2]
    path = [list(start)]
    candidates = []
    for box in boxes:
        interval = footprint_interval(start, direction, box)
        top = box['center'][2]+box['size'][2]/2
        if interval and top < z+.006 and top > floor_z+.005:
            candidates.append((top, interval))
    for top, (entry, leave) in sorted(candidates, reverse=True):
        if entry <= r+.008 and leave >= r and top <= z+.006:
            # Follow the top, then its outer face; never jump through the box.
            z = min(z, top+.003)
            path.append([start[0]+direction[0]*r, start[1]+direction[1]*r, z])
            r = leave+.006
            path.append([start[0]+direction[0]*r, start[1]+direction[1]*r, z])
    # Small outward separation keeps the descending film outside vertical faces.
    r += .008
    path.append([start[0]+direction[0]*r, start[1]+direction[1]*r, max(floor_z+.003, z-.035)])
    path.append([start[0]+direction[0]*(r+.012), start[1]+direction[1]*(r+.012), floor_z+.003])
    return path


def choose_spill_side(center, size, yaw, rim_z, boxes):
    """Prefer the front, then an exposed side with the shortest supported run."""
    choices=[]
    for side in range(4):
        angle=yaw+side*math.pi/2
        direction=[math.sin(angle),-math.cos(angle)]
        depth=size[1 if side%2==0 else 0]
        start=[center[i]+direction[i]*(depth/2+.004) for i in (0,1)]
        blocked=False
        run=0.
        for box in boxes:
            hit=footprint_interval(start,direction,box)
            if not hit:
                continue
            top=box['center'][2]+box['size'][2]/2
            bottom=box['center'][2]-box['size'][2]/2
            if bottom >= rim_z:
                continue  # Ceilings and suspended cabinets cannot carry runoff.
            if hit[0] < (.4 if box.get('category')=='wall' else .02):
                if top > rim_z+.012:
                    blocked=True
                elif top <= rim_z+.006:
                    run=max(run,hit[1])
        choices.append((int(blocked),int(side!=0),run,side))
    return min(choices)[3], choices


def resample_path(points, count):
    # Keep every corner: uniform arc-length sampling could cut through a worktop.
    if len(points) > count:
        raise ValueError('Too many runoff surfaces for water mesh resolution')
    lengths = [math.dist(a,b) for a,b in zip(points,points[1:])]
    steps = [1]*len(lengths)
    for _ in range(count-len(points)):
        index=max(range(len(lengths)),key=lambda i:lengths[i]/steps[i])
        steps[index]+=1
    result = [points[0]]
    for a,b,n in zip(points,points[1:],steps):
        for i in range(1,n+1):
            result.append(list(b) if i==n else [x+(y-x)*i/n for x,y in zip(a,b)])
    return result


def spill_mesh(center, size, yaw, surface_z, rim_z, flow_fraction, time, floor_z,
               boxes=(), elliptical=False, side=0):
    """A broad connected film across the lip with narrower irregular lower lobes."""
    # Front, right, back, left. Side selection is geometric, never camera-driven.
    angle = yaw+side*math.pi/2
    tangent = (math.cos(angle), math.sin(angle))
    outward = (math.sin(angle), -math.cos(angle))
    width, depth = (size[0], size[1]) if side % 2 == 0 else (size[1], size[0])
    span = width*(.28+.48*math.sqrt(max(0., min(1., flow_fraction))))
    columns, rows = 41, 25
    points, landings = [], []
    for j in range(columns):
        u = j/(columns-1)
        x = (u-.5)*span
        edge = depth/2
        if elliptical:
            edge *= math.sqrt(max(0., 1-(x/(width/2))**2))
        def world(distance, z):
            return [center[0]+tangent[0]*x+outward[0]*distance,
                    center[1]+tangent[1]*x+outward[1]*distance, z]
        lip = [world(edge-.025, surface_z+.0006), world(edge-.012, rim_z+.001),
               world(edge+.004, rim_z+.0005)]
        tail = runoff_path(lip[-1], outward, floor_z, boxes)
        # Preserve the sharp lip explicitly; the remaining rows sample the route.
        route = lip[:2]+resample_path(tail, rows-2)
        landings.append(route[-1])
        for k, point in enumerate(route):
            fall = max(0., (k-3)/(rows-4))
            taper = .24*fall
            drift = (-x*taper + .006*fall*math.sin(u*23+k*.35))
            point = [point[0]+tangent[0]*drift, point[1]+tangent[1]*drift, point[2]]
            if k == rows-1:
                landings[-1] = point
            if k > 2 and k < rows-1:
                # Millimetre-scale ripples along the outside normal only.
                wave = .0015*(1+math.sin(u*37-time*3+k*.8))
                point = [point[0]+outward[0]*wave, point[1]+outward[1]*wave, point[2]]
            points.append(point)
    indices = []
    for j in range(columns-1):
        for k in range(rows-1):
            # A continuous upper film separates into several broad rivulets below.
            u = (j+.5)/(columns-1)
            separation = max(0., (k/(rows-1)-.36)/.64)
            if abs(math.sin(u*math.pi*4+.24*math.sin(u*19))) < .62*separation:
                continue
            if min(u,1-u) < .035*separation*(1+math.sin(k*.6+time*.7)):
                continue
            a = j*rows+k
            indices.extend((a, a+rows, a+rows+1, a, a+rows+1, a+1))
    return points, [3]*(len(indices)//3), indices, landings


def puddle_mesh(landings, volume_l, floor_z, outward, boxes=()):
    """An irregular footprint grown from the whole landing line, clipped at solids."""
    if not landings:
        return [], [], []
    center = [sum(p[i] for p in landings)/len(landings) for i in (0, 1)]
    tangent = (-outward[1], outward[0])
    half_span = math.dist(landings[0], landings[-1])/2
    radius = math.sqrt(max(0., volume_l)*.001/(math.pi*.002))
    a, b = max(.005, half_span+radius*.65), max(.005, radius*.8)
    # Spread mostly outwards, rather than disappearing beneath the cabinet.
    center = [center[i]+outward[i]*b*.65 for i in (0, 1)]
    points = [[*center, floor_z+.002]]
    for i in range(80):
        angle = 2*math.pi*i/80
        ripple = 1+.08*math.sin(5*angle+.7)+.045*math.sin(9*angle)
        p = [center[k]+ripple*(tangent[k]*a*math.cos(angle)+outward[k]*b*math.sin(angle)) for k in (0, 1)]
        points.append([*p, floor_z+.002])
    indices = []
    # Subtract solid footprints geometrically. Dropping intersecting fan triangles
    # would leave large artificial triangular holes extending into the open floor.
    floor_boxes = [box for box in boxes if box['center'][2]-box['size'][2]/2 < floor_z+.015]
    for i in range(80):
        tri = (0, i+1, (i+1)%80+1)
        indices.extend(tri)
    if not floor_boxes:
        return points, [3]*(len(indices)//3), indices
    clipped=[]
    for i in range(0,len(indices),3):
        polygons=[[points[n] for n in indices[i:i+3]]]
        for box in floor_boxes:
            polygons=[part for polygon in polygons for part in subtract_footprint(polygon,box)]
        for polygon in polygons:
            for j in range(1,len(polygon)-1):
                clipped.extend((polygon[0],polygon[j],polygon[j+1]))
    return clipped, [3]*(len(clipped)//3), list(range(len(clipped)))


def subtract_footprint(polygon,box):
    """Polygon difference with an oriented rectangle, returned as convex pieces."""
    c,s=math.cos(box['yaw']),math.sin(box['yaw'])
    result=[]
    remaining=polygon
    for axis in (0,1):
        for sign in (-1,1):
            if len(remaining)<3:
                return result
            def distance(p):
                dx,dy=p[0]-box['center'][0],p[1]-box['center'][1]
                coordinate=c*dx+s*dy if axis==0 else -s*dx+c*dy
                return box['size'][axis]/2+.004-sign*coordinate
            inside,outside=[],[]
            for p,q in zip(remaining,remaining[1:]+remaining[:1]):
                a,b=distance(p),distance(q)
                (inside if a>=0 else outside).append(p)
                if (a>=0)!=(b>=0):
                    t=a/(a-b)
                    hit=[x+(y-x)*t for x,y in zip(p,q)]
                    inside.append(hit);outside.append(hit)
            if len(outside)>=3:
                result.append(outside)
            remaining=inside
    return result
