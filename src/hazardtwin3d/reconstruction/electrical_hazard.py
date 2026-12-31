"""Electrical scene prompts and deterministic initial-state geometry, isolated from fire."""
import math

from .schema import SceneSpecError

OBSERVATION_GUIDANCE = """
Electrical-hazard reference: inventory the sink, faucet, nearby electrical appliance,
wall outlet, visible power cord, countertop, room boundaries and robot separately.
Preserve observed appliance identity; do not guess a brand or hidden wiring.
The user requires a FULL sink in the generated initial scene. Water not visible in
the reference is user-supplied scenario context, not observed pixel evidence.
Describe cord routing and socket connection only where visible; mark uncertainty.
The user overrides the reference for generation: the basin must contain water only,
and all power cords must be routed outside the basin opening. Still inventory
visible sponges/clutter truthfully; planning will relocate them onto adjacent counters.
Do not introduce a stove, oil pot, flames, smoke, sparks or electric arcs.
"""
PLANNING_GUIDANCE = """
Independent ELECTRICAL_HAZARD scenario: reconstruct the reference with a sink full
of water and an electrical appliance standing on the adjacent countertop. Preserve
observed IDs and appearance. Appliances MUST use supplied native/prebuilt assets.
Never construct an appliance from Cube/Cylinder/Sphere/detail_parts or custom
geometry. If the exact appliance is unavailable, select another supplied existing
electrical appliance and record the substitution in assumptions. Preserve its
real model identity, proportions, texture and visible controls. The catalog's
electrical_appliance default is a native coffee maker, not a bounding-box model.
Up to 24 objects are allowed. Missing required water,
sink, countertop or outlet may be added with scenario_ IDs, source_kind=scenario,
source_observation_id equal to the new ID, and an explanation in assumptions.
Use electrical_sink for the hollow basin and electrical_water for a thin water
surface, with water contained_in sink. The compiler constructs the open basin
bottom and four walls and places the water 1 cm below its rim. Sink size_m is the
OUTER basin width/depth/height (height >=0.08 m), not the entire cabinet.
Prefer existing counter/top slab assets as separate left/right/rear slabs around
the basin. Each slab is a logical object with its own footprint and support height,
not a detail part of a tiny parent strip. Faucet and appliance must be supported
by the specific slab actually under their base. Do not author a worktop_opening
compound asset when separate existing slabs suffice. Use electrical_faucet for
a reference-visible gooseneck faucet; it renders as a continuous smooth pipe mesh
with a base and side handle, not bead-like primitive parts. Prefer its default
size [0.08,0.24,0.40] m and preserve realistic tube proportions; do not flatten
its depth to 0.04 m. The spout points along LOCAL -Y. The mounting stem is near
local +Y at about 0.11 m for the default size: offset the logical center forward
so that this stem/base rests fully on the rear countertop strip. The spout may
project above the basin but must remain above the water. No custom sphere chains
are needed for the bend; customize only essential missing geometry.
Use a standalone basin supported_by a counter, or split surrounding worktop into
slabs leaving a real opening: never put a solid countertop through the basin.
The appliance must have supported_by countertop/counter/table/lower_cabinet and
stand beside the sink without intersecting the basin. Adjacent placement is
checked after shared geometry repairs: the edge gap may be up to half the basin
width or depth, whichever is larger, rather than a fixed 20 cm limit. Keep it upright,
out of the water and not overhanging the basin. Reuse exact appliance assets when
available; author distinctive housing/details only if catalog geometry is inadequate.
USER OVERRIDE (takes priority over reference fidelity): the sink contains ONLY
water. Move any reference-visible sponge, cloth, brush, utensils or other clutter
to an adjacent dry countertop; preserve observed IDs instead of deleting objects.
Remove their contained_in sink relations, declare the new supported_by relation
as relation_assumptions with the user requirement as its reason, and update any
relative_pose. Do not add drain accessories or clutter inside the basin.
All power cords must route OUTSIDE the basin opening, including above it: route
along rear/side countertop strips or the backsplash, never across the water.
Keep the complete cable thickness outside the opening, not just segment centers.
For a compound cable, check every visible detail part, not its hidden parent box.
These two deviations from the reference are intentional and must not be flagged
as fidelity defects by the auditor.
Represent reference-visible outlet/plug/cord using declarative geometry; keep the
cord visually continuous from appliance to outlet, with uncertain hidden routing
explicitly documented. No invented electrical simulation or live-power claims.
The shared runtime makes the task appliance movable and binds the standard
immersion-triggered electrical visual proxy. Keep it initially dry on its counter.
Do not generate custom arcs, sparks, effect meshes or an alternative effect model.
Powered status is an explicit task simulation assumption, not a fact observed in
the reference. Keep the route from the appliance toward the open basin accessible.
Complete a closed indoor floor/four walls/ceiling using scenario additions for
hidden architecture. Keep camera inside, with readable floor-wall junctions and
both water surface and appliance visible; use a slightly elevated view if needed.
Use one FrankaPanda on its OWN freestanding robot pedestal beside the worktop.
The user explicitly requires a separate stand: never mount the arm on the sink
worktop, appliance counter or a kitchen cabinet. If the reference base is cropped,
record it as unknown and add a scenario_ pedestal using electrical_robot_pedestal.
Declare robot supported_by pedestal and pedestal supported_by floor. Keep the
pedestal footprint outside countertop/cabinet footprints, resting at floor Z=0,
and aim the arm toward the sink without intersecting the work area. Match the
reference working height by pedestal dimensions, not by mounting on the counter.
For compound cord assets an alpha-zero root with detail_parts is a grouping
envelope: the framework hides this root explicitly; visible cable segments stay.
Never use a large opaque cube to represent a cable loop.
Initial state has no fire, smoke, sparks, arcs, electrocution or appliance immersed
in water. Water is a visual surface, not a fluid simulation. Do not add a stove or
cooking oil merely because other pipeline examples are kitchens.
"""
REVIEW_GUIDANCE = """
Electrical-specific P0: missing/openly empty sink, solid-filled basin, water above
rim, submerged/floating appliance, robot mounted on a worktop instead of its own
freestanding pedestal, opaque cable-envelope blocks, worktop blocking the basin, or visible incident
effects in the initial state. P1: appliance not adjacent to sink, missing visible
cord/outlet, water obscured, wrong appliance identity or robot/reference layout.
Inspect the electrical_hazard metadata and rendered water/basin/appliance together.
USER OVERRIDE: any object other than water inside the basin, or any cable crossing
the basin opening at any height, fails the review. Moving observed clutter to a
dry countertop and routing cables around the basin are REQUIRED deviations from
the reference, not reference-fidelity defects. Check visible compound cable parts.
Do not demand a stove, pot, oil, burner or fire controls for this profile.
"""


def prepare_electrical_scene(objects, spec, catalog, validate_layout=True, engine_objects=None):
    """Build a hollow basin and validate task layout after support resolution."""
    def category(obj):
        return catalog[obj['asset_ref']]['category']

    sinks = [o for o in objects.values() if category(o) == 'sink']
    waters = [o for o in objects.values() if category(o) == 'water']
    from .appliance_assets import COUNTERTOP_APPLIANCE_CATEGORIES
    appliances = [o for o in objects.values() if category(o) in COUNTERTOP_APPLIANCE_CATEGORIES]
    # Wall-mounted background appliances are not countertop manipulation targets.
    mounted_background = {rel['subject'] for rel in spec.get('relations', [])
                          if rel['predicate'] == 'supported_by' and rel['object'] in objects
                          and category(objects[rel['object']]) in {'wall', 'upper_cabinet', 'top_cabinet'}}
    appliances = [o for o in appliances if o['id'] not in mounted_background]
    if not sinks or not waters or not appliances:
        raise SceneSpecError('electrical_hazard requires sink, water and electrical appliance')
    relations = spec.get('relations', [])
    states = []
    for sink in sinks:
        from .basin_geometry import prepare_full_basin
        water = prepare_full_basin(sink, waters, relations)
        w, d, h = sink['size_m']
        if not validate_layout:
            continue
        nearby = []
        adjacency_checks = []
        max_gap = .5 * max(w, d)
        yaw = 2*math.atan2(sink['orientation_xyzw'][2],sink['orientation_xyzw'][3])
        for appliance in appliances:
            supports = [r['object'] for r in relations if r['subject']==appliance['id'] and r['predicate']=='supported_by']
            if not any(category(objects[parent]) in {'countertop','counter','table','lower_cabinet','cabinet'} for parent in supports):
                raise SceneSpecError('electrical_hazard appliance must be supported_by a countertop or cabinet')
            dx,dy=[appliance['position_m'][i]-sink['position_m'][i] for i in (0,1)]
            x,y=dx*math.cos(yaw)+dy*math.sin(yaw),-dx*math.sin(yaw)+dy*math.cos(yaw)
            ayaw=2*math.atan2(appliance['orientation_xyzw'][2],appliance['orientation_xyzw'][3])-yaw
            aw,ad=appliance['size_m'][:2]
            ex=(abs(math.cos(ayaw))*aw+abs(math.sin(ayaw))*ad)/2
            ey=(abs(math.sin(ayaw))*aw+abs(math.cos(ayaw))*ad)/2
            gx,gy=abs(x)-w/2-ex,abs(y)-d/2-ey
            gap=math.hypot(max(gx,0),max(gy,0))
            height_difference = abs(appliance['position_m'][2]-appliance['size_m'][2]/2-(sink['position_m'][2]+h/2))
            adjacency_checks.append(dict(appliance_id=appliance['id'],edge_gap_m=round(gap,4),
                                         max_gap_m=round(max_gap,4),height_difference_m=round(height_difference,4),
                                         sink_position_m=sink['position_m'],appliance_position_m=appliance['position_m']))
            if max(gx,gy)>=-1e-6 and gap<=max_gap+1e-6 and height_difference<=.3:
                nearby.append(appliance['id'])
        if not nearby:
            raise SceneSpecError(f'electrical_hazard requires an appliance beside the sink after geometry repairs; '
                                 f'maximum edge gap is half the larger basin dimension ({max_gap:.3f} m). '
                                 f'Actual checks: {adjacency_checks}. Move the appliance on its support toward the '
                                 'sink, preserving support and keeping basin interior and cable routes clear.')
        states.append(dict(sink_id=sink['id'],water_id=water['id'],appliance_ids=nearby,water_clearance_below_rim_m=.01,adjacency_checks=adjacency_checks))
    if validate_layout:
        validate_clear_basin(objects, spec, catalog, engine_objects)
    if validate_layout and spec.get("robot"):
        validate_robot_pedestal(objects, spec, catalog)
    return dict(initial_state='full_sink_appliance_beside_sink',basins=states,
                water_model='visual_surface',electrical_dynamics=False)


def validate_robot_pedestal(objects, spec, catalog, profile="electrical_hazard"):
    """Require the user-requested freestanding support without prescribing layout."""
    robots = [obj for obj in objects.values() if obj['object_type'] == 'Robot']
    if len(robots) != 1:
        raise SceneSpecError(f'{profile} requires one robot object supported_by its own freestanding pedestal')
    robot = robots[0]
    supports = [objects[r['object']] for r in spec.get('relations', [])
                if r['subject'] == robot['id'] and r['predicate'] == 'supported_by']
    if len(supports) != 1 or catalog[supports[0]['asset_ref']]['category'] not in {
            'robot_pedestal', 'pedestal', 'robot_support', 'stand'}:
        raise SceneSpecError(f'{profile} robot must be supported_by its own pedestal, not a countertop or cabinet')
    pedestal = supports[0]
    from .floor_support import validate_floor_support
    validate_floor_support(objects, spec.get('relations', []), pedestal, profile,
                           label='robot pedestal', catalog=catalog)


def validate_clear_basin(objects, spec, catalog, engine_objects=None, profile="electrical_hazard"):
    """User override: water only inside; cables cannot cross the opening at any Z."""
    from .geometry import _horizontal_overlap, _vertical_overlap
    category = lambda obj: catalog[obj['asset_ref']]['category']
    sinks = [obj for obj in objects.values() if category(obj) == 'sink']
    for relation in spec.get('relations', []):
        if (relation['predicate'] == 'contained_in'
                and category(objects[relation['object']]) == 'sink'
                and category(objects[relation['subject']]) != 'water'):
            raise SceneSpecError(f"{profile} water-only basin: move {relation['subject']} to a dry countertop and remove its contained_in sink relation")
    by_engine = {item['name']: item for item in (engine_objects or [])}
    for sink in sinks:
        opening = {**sink, 'size_m': [sink['size_m'][0]-.024, sink['size_m'][1]-.024, sink['size_m'][2]-.012]}
        opening['position_m'] = list(sink['position_m'])
        opening['position_m'][2] += .006
        for obj in objects.values():
            if obj['id'] == sink['id'] or category(obj) == 'water':
                continue
            asset = catalog[obj['asset_ref']]
            labels = [category(obj), *asset.get('compatible_categories', [])]
            is_cord = any(any(word in label.lower() for word in ('cord', 'cable', 'wire')) for label in labels)
            shapes = []
            if by_engine and obj.get('engine_objects'):
                for name in obj['engine_objects']:
                    if obj.get('hidden_root') and name == obj['id']:
                        continue
                    item = by_engine.get(name)
                    if item is None:
                        continue
                    shapes.append(dict(id=name, position_m=item['position'], size_m=item['scale'] if 'scale' in item else item['bounding_box'],
                                       orientation_xyzw=item['orientation']))
            elif not obj.get('hidden_root'):
                shapes = [obj]
            for shape in shapes:
                if _horizontal_overlap(shape, opening) <= 1e-6:
                    continue
                if is_cord:
                    raise SceneSpecError(f"{profile} cable {shape['id']} crosses sink opening {sink['id']}; route every visible segment outside the basin, including above it")
                if _vertical_overlap(shape, opening) > 1e-6:
                    raise SceneSpecError(f"{profile} water-only basin: {shape['id']} occupies sink interior {sink['id']}; move it to a dry countertop")
