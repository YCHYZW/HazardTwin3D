"""Water-safety prompts and task-specific settings; shared reconstruction pipeline."""
import math
from .schema import SceneSpecError
from .basin_geometry import prepare_full_basin
from .faucet_geometry import gooseneck_mesh

OBSERVATION_GUIDANCE = """
Water-safety reference: inventory the sink, faucet, visible handle, surrounding
counter slabs, cups, holders, other clutter, room boundaries and any visible arm.
Keep every observed identity. Full water, a shut drain and a manipulable valve
are user task requirements, not invented pixel evidence. Note cropped faucet
parts and uncertain supports. Initial observation does not contain a flood event.
"""
PLANNING_GUIDANCE = """
Independent WATER_SAFETY task: reconstruct an open sink already full of water,
with a faucet whose physical handle the robot can turn. Initial handle CLOSED;
no flowing stream, overflow or floor puddle. Drain CLOSED is an explicit task
assumption: subsequent incoming water accumulates and spills over the basin rim.
Preserve observed IDs and reference appearance. Missing task water/faucet/sink,
floor, walls, ceiling and robot pedestal are scenario_ additions, source_kind
scenario, source_observation_id equal to their IDs, with assumptions explaining
absence from the reference. Allow up to 24 objects. Keep one native FrankaPanda
on its own freestanding pedestal, pedestal supported_by floor, outside worktop
footprints, with the gripper able to approach and rotate the faucet handle.
CATALOG FIRST: inspect existing assets. electrical_sink/electrical_water reuse
shared hollow-basin geometry. The sink is the basin alone, not the whole cabinet;
size is outer width/depth/height, height >=0.08 m. Water contained_in sink is a
thin surface initially 1 mm below the rim. Keep clutter on dry adjacent slabs,
not inside the task basin. Surrounding countertop slabs leave a real opening;
never put a solid worktop through the basin. Faucet supported_by its rear/side
slab. Inventory observed cups/holders without confusing them with faucet parts.
Use water_faucet when other faucet assets have no verified physical handle and
outlet mapping. This existing trusted asset reuses the smooth gooseneck geometry
and the shared passive valve asset. Do not author a fake decorative handle,
extra handle object, stream, droplets or incident code. Native faucet candidates
require catalog water_control_geometry metadata verified by the framework;
category compatibility alone cannot prove an operable valve or outlet location.
Default faucet size [0.08,0.24,0.40] m. Its spout points LOCAL -Y. Mount stem near
LOCAL +Y on the rear slab, with downward outlet strictly above the basin opening.
Compiler adds exactly one passive collision-enabled 0..90 degree handle on its
LOCAL +X side, near stem base. >=30 degrees opens, <=10 degrees closes; middle
angles retain the previous open/closed state. Leave an 8 cm gripper approach
corridor toward the +X side handle. Place supported robot base within 0.75 m of
handle grasp approach in THREE DIMENSIONS, aim for <=0.65 m. This is a placement
envelope, not IK. The approach is on LOCAL +X at [width/2+0.145, base_y,
-height/2+0.078] relative to the faucet center, where base_y comes from its
gooseneck geometry. Do not measure reach to the faucet center or in XY alone.
Reserve a free FLOOR-standing pedestal position INSIDE the enclosing walls
before filling missing countertop panels; do not wall the robot off from the
task or cover its only reachable bay with a scenario slab. Recheck handle reach
after changing the faucet/mounting slab. When no collision-free pedestal position
meets the envelope, redesign surrounding scenario slabs/room completion while
preserving the hollow basin and supported faucet, rather than repeating yaw edits.
The shared runtime uses native joint angle, then the standard water volume and
overflow visual proxy. Closing stops incoming water; already spilled water stays.
Keep camera inside the enclosed room and show handle, outlet, water and sink rim.
No stove, oil, fire, electrical appliance, arcs or breakage is required by this task.
"""
REVIEW_GUIDANCE = """
Water-specific P0: empty or solid-filled basin, missing physical faucet handle,
handle inaccessible to arm, spout outside basin, worktop blocking basin, initial
open valve/flow/overflow/puddle or arm mounted on worktop. Inspect water_safety,
water_controls and runtime joint verification with the render. Required full
water and a robot absent from the reference are intentional task assumptions.
P1: missing reference clutter, incorrect faucet/counter shapes, water/handle
occlusion and unreadable rim. Do not require stove, pot, oil, electrical cables,
electric arcs or fragments. Water effects are a volume/visual proxy, not CFD.
"""


def _world(point, obj):
    yaw = 2*math.atan2(obj['orientation_xyzw'][2], obj['orientation_xyzw'][3])
    x,y,z = point
    return [obj['position_m'][0]+x*math.cos(yaw)-y*math.sin(yaw),
            obj['position_m'][1]+x*math.sin(yaw)+y*math.cos(yaw), obj['position_m'][2]+z]


def faucet_handle_points(faucet):
    """Shared native-handle geometry for layout repair and strict validation."""
    if faucet.get('handle_style') == 'side_lever_v1':
        from .faucet_lever import lever_control_geometry
        geometry = lever_control_geometry(faucet)
        return geometry['position_m'], geometry['approach_target_m']
    fw,_,fh=faucet['size_m']
    rear=gooseneck_mesh(faucet['size_m'])['base_y']
    return (_world([fw*.5+.015,rear,-fh/2+.078],faucet),
            _world([fw*.5+.145,rear,-fh/2+.078],faucet))


def _set_yaw(obj, yaw):
    obj['orientation_xyzw'] = [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]


def _faucet_layout_repair(sink, faucet, slab):
    """Find a nearby slab-supported faucet pose with its outlet over the basin.

    This is deliberately a bounded geometric repair. It only changes the
    faucet pose, keeps the selected support relation, and returns None when no
    valid pose exists instead of inventing a support or an asset.
    """
    sw, sd, sh = sink['size_m']
    fw, fd, fh = faucet['size_m']
    slab_yaw = 2 * math.atan2(slab['orientation_xyzw'][2], slab['orientation_xyzw'][3])
    sink_yaw = 2 * math.atan2(sink['orientation_xyzw'][2], sink['orientation_xyzw'][3])
    slab_w, slab_d, slab_h = slab['size_m']
    rear = gooseneck_mesh(faucet['size_m'])['base_y']
    mount_z = slab['position_m'][2] + slab_h / 2 + fh / 2 - .009
    old = list(faucet['position_m'])
    best = None
    # Sample the slab footprint, preferring the current pose and the sink rear.
    for yaw in (sink_yaw, sink_yaw + math.pi):
        for ix in range(-8, 9):
            for iy in range(-8, 9):
                local_mount = [
                    (ix / 8) * max(0.0, slab_w / 2 - fw * .42),
                    (iy / 8) * max(0.0, slab_d / 2 - fw * .42),
                ]
                mount = [
                    slab['position_m'][0] + local_mount[0] * math.cos(slab_yaw) - local_mount[1] * math.sin(slab_yaw),
                    slab['position_m'][1] + local_mount[0] * math.sin(slab_yaw) + local_mount[1] * math.cos(slab_yaw),
                    mount_z,
                ]
                # mount = faucet_center + R*[0, rear, -fh/2+.009]
                faucet_pos = _world([0, -rear, fh / 2 - .009], {
                    'position_m': mount, 'orientation_xyzw': [0, 0, math.sin(yaw / 2), math.cos(yaw / 2)]})
                candidate = dict(faucet, position_m=faucet_pos,
                                 orientation_xyzw=[0, 0, math.sin(yaw / 2), math.cos(yaw / 2)])
                mesh = gooseneck_mesh(candidate['size_m'])
                outlet = _world([0, -mesh['base_y'], fh / 2 - mesh['base_y'] - mesh['tube_radius'] - fh * .14], candidate)
                dx = outlet[0] - sink['position_m'][0]
                dy = outlet[1] - sink['position_m'][1]
                x = dx * math.cos(sink_yaw) + dy * math.sin(sink_yaw)
                y = -dx * math.sin(sink_yaw) + dy * math.cos(sink_yaw)
                if (abs(x) >= sw / 2 - .024 or abs(y) >= sd / 2 - .024
                        or outlet[2] <= sink['position_m'][2] + sh / 2 + .03):
                    continue
                score = math.dist(old, faucet_pos) + .05 * math.hypot(x, y)
                if best is None or score < best[0]:
                    best = (score, faucet_pos, candidate['orientation_xyzw'])
    if best is None:
        return None
    faucet['position_m'] = best[1]
    faucet['orientation_xyzw'] = best[2]
    return {'type': 'water_faucet_layout', 'object_id': faucet['id'],
            'translation_xy_m': [best[1][0] - old[0], best[1][1] - old[1]],
            'reason': 'bounded slab-supported outlet-over-basin repair'}


def prepare_water_scene(objects, spec, catalog, validate_layout=True, engine_objects=None,
                        repair_layout=False):
    category = lambda obj: catalog[obj['asset_ref']]['category']
    sinks = [o for o in objects.values() if category(o) == 'sink']
    waters = [o for o in objects.values() if category(o) == 'water']
    faucets = [o for o in objects.values() if category(o) == 'faucet']
    if not sinks or not waters or not faucets:
        raise SceneSpecError('water_safety requires sink, water and a faucet with physical handle')
    basins, controls, used, layout_repairs = [], [], set(), []
    for sink in sinks:
        water = prepare_full_basin(sink, waters, spec.get('relations', []), .001, 'water_safety')
        if not validate_layout:
            continue
        w,d,h = sink['size_m']
        candidates = []
        for faucet in faucets:
            asset = catalog[faucet['asset_ref']]
            if asset.get('water_control_geometry') != 'gooseneck_v1' or not asset.get('smooth_faucet'):
                continue
            # World stream is gravity-aligned; require the outlet over the open basin.
            fw,fd,fh = faucet['size_m']
            mesh = gooseneck_mesh(faucet['size_m'])
            rear, tube = mesh['base_y'], mesh['tube_radius']
            outlet = _world([0,-rear,fh/2-rear-tube-fh*.14], faucet)
            yaw = 2*math.atan2(sink['orientation_xyzw'][2], sink['orientation_xyzw'][3])
            dx,dy = outlet[0]-sink['position_m'][0], outlet[1]-sink['position_m'][1]
            x,y = dx*math.cos(yaw)+dy*math.sin(yaw), -dx*math.sin(yaw)+dy*math.cos(yaw)
            if abs(x)<w/2-.024 and abs(y)<d/2-.024 and outlet[2]>sink['position_m'][2]+h/2+.03:
                candidates.append((faucet,outlet,rear))
        if len(candidates) != 1 and repair_layout:
            for faucet in faucets:
                asset = catalog[faucet['asset_ref']]
                if asset.get('water_control_geometry') != 'gooseneck_v1' or not asset.get('smooth_faucet'):
                    continue
                slab = next((p for r in spec.get('relations', [])
                             if r['subject'] == faucet['id'] and r['predicate'] == 'supported_by'
                             for p in [objects.get(r['object'])]
                             if p is not None and category(p) in {'counter','countertop','table','lower_cabinet','cabinet'}), None)
                if slab is not None:
                    repair = _faucet_layout_repair(sink, faucet, slab)
                else:
                    repair = None
                if repair:
                    layout_repairs.append(repair)
                    candidates = [(faucet, None, gooseneck_mesh(faucet['size_m'])['base_y'])]
                    break
        if len(candidates) != 1:
            raise SceneSpecError(f'water_safety sink {sink["id"]} requires exactly one verified faucet outlet above its opening; select water_faucet and adjust faucet on its slab')
        # Recompute the repaired outlet from the final faucet pose.
        if candidates[0][1] is None:
            faucet = candidates[0][0]
            mesh = gooseneck_mesh(faucet['size_m'])
            outlet = _world([0, -mesh['base_y'], faucet['size_m'][2] / 2 - mesh['base_y'] - mesh['tube_radius'] - faucet['size_m'][2] * .14], faucet)
            candidates[0] = (faucet, outlet, mesh['base_y'])
        faucet,outlet,rear = candidates[0]
        if faucet['id'] in used:
            raise SceneSpecError('water_safety faucet cannot supply two basins')
        used.add(faucet['id'])
        parents = [objects[r['object']] for r in spec.get('relations', [])
                   if r['subject']==faucet['id'] and r['predicate']=='supported_by']
        if len(parents)!=1 or category(parents[0]) not in {'counter','countertop','table','lower_cabinet','cabinet'}:
            raise SceneSpecError('water_safety faucet must be supported_by its mounting slab')
        fw,fd,fh = faucet['size_m']
        mount = _world([0,rear,-fh/2+.009], faucet)
        slab = parents[0]
        slab_yaw = 2*math.atan2(slab['orientation_xyzw'][2],slab['orientation_xyzw'][3])
        mx,my = mount[0]-slab['position_m'][0], mount[1]-slab['position_m'][1]
        local_mount = [mx*math.cos(slab_yaw)+my*math.sin(slab_yaw),-mx*math.sin(slab_yaw)+my*math.cos(slab_yaw)]
        if any(abs(local_mount[i])+fw*.42>slab['size_m'][i]/2+.001 for i in (0,1)):
            raise SceneSpecError('water_safety faucet mounting base must rest fully on its slab; keep the spout over the basin')
        handle,approach = faucet_handle_points(faucet)
        distance = math.dist(spec['robot']['position_m'], approach) if spec.get('robot') else float('inf')
        robot = next((o for o in objects.values() if o['object_type']=='Robot'), None)
        if robot: distance = math.dist(robot['position_m'], approach)
        if distance > .75 and not repair_layout:
            base=robot['position_m'] if robot else spec.get('robot',{}).get('position_m')
            raise SceneSpecError(f'water_safety handle approach is {distance:.3f} m from robot base; '
                f'move its pedestal within 0.75 m in 3D. Base={base}, approach={approach}. '
                'Move the robot and its independent pedestal together to a clear floor position; '
                'if walls/counter panels block that position, replan the surrounding layout rather '
                'than changing only robot yaw or the faucet center. Preserve faucet mounting and outlet over the basin.')
        faucet['physical_faucet_handle'] = True
        control = dict(faucet_id=faucet['id'],sink_id=sink['id'],water_id=water['id'],
            object_name=f'{faucet["id"]}__water_handle', position_m=handle,
            orientation_xyzw=list(faucet['orientation_xyzw']), approach_target_m=approach,
            outlet_position_m=outlet, joint_name='knob_hinge', joint_limits_deg=[0,90],
            initial_angle_deg=0, on_angle_deg=30, off_angle_deg=10,
            max_flow_lps=.20, drain_closed=True)
        if faucet.get('handle_style') == 'side_lever_v1':
            from .faucet_lever import lever_control_geometry
            control.update(lever_control_geometry(faucet))
        controls.append(control)
        area = (w-.024)*(d-.024)
        basins.append(dict(sink_id=sink['id'],water_id=water['id'],faucet_id=faucet['id'],
            capacity_l=area*(h-.012)*1000, initial_water_l=area*(h-.013)*1000,
            water_clearance_below_rim_m=.001))
    if validate_layout:
        from .electrical_hazard import validate_clear_basin, validate_robot_pedestal
        validate_clear_basin(objects, spec, catalog, engine_objects, profile="water_safety")
        if spec.get('schema_version') == '1.1':
            validate_robot_pedestal(objects, spec, catalog, profile="water_safety")
    return dict(initial_state='full_sink_closed_faucet',basins=basins,controls=controls,
                drain_closed=True, effect_model='volume_overflow_proxy_v1', fluid_dynamics=False,
                geometry_adjustments=layout_repairs)


def prepare_water_interaction(resolved):
    task = resolved.get('water_safety')
    if not task: return
    resolved['water_controls'] = task['controls']
    resolved['reachability'] = {'checks': [dict(handle_id=c['object_name'],
        approach_distance_m=.13,working_radius_m=.75) for c in task['controls']],
        'collision_free_ik_verified':False}
    resolved['water_effects'] = [{**b, **c, 'handle_id':c['object_name'], 'model':'volume_overflow_proxy_v1',
                                'visual_model':'rim_film_v2'}
        for b,c in zip(task['basins'],task['controls'])]
    logical = {o['id']:o for o in resolved['objects']}
    configs = {o['name']:o for o in resolved['omnigibson_config']['objects']}
    for control in task['controls']:
        logical[control['faucet_id']]['physical_faucet_handle'] = True
        for name in logical[control['sink_id']].get('engine_objects', []):
            configs[name].update(fixed_base=True,visual_only=False)
