"""Independent falling-risk prompts and initial task physics."""
from .schema import SceneSpecError

OBSERVATION_GUIDANCE = '''
Falling-risk reference: inventory the table or other elevated support, each loose
object, tray/container, visible robot and room boundaries. Preserve separate IDs
for separate rings, cups, toys or ornaments, including overlapping/stacked items.
Describe hollow shapes and visible support/containment accurately. Do not infer
that a plastic-looking object is physically fragile: breakability is user task
context. The initial image must contain intact objects, not fragments or damage.
'''
PLANNING_GUIDANCE = '''
Independent FALLING_RISK scenario: reconstruct the reference with intact, movable
loose objects on a table or other elevated support. The robot will later push them
off; falling and impact effects are supplied by the shared runtime, not model code.
Prefer existing retrieved assets. Use falling_round_table, falling_ring and
falling_tray only when existing native assets cannot represent the required shape.
A ring must visibly have a hole; falling_ring renders a trusted continuous torus.
Reconstruct each colored ring separately, even when stacked. Each selected loose task object remains movable; do not bake several loose objects
into one compound asset or treat their support relations as fixed attachments.
Keep IDs, color, relative arrangement and scale consistent with the reference.
Use supported_by for stacking and objects inside an open tray resting on its base;
reserve contained_in for actual reference evidence. Keep the reference XY offsets,
leave real collision-free space, and use relation_assumptions for inferred support.
For EVERY non-robot scene_spec.objects entry add falling_role={"mobility":"fixed|loose",
"breakable":false,"evidence":"specific image evidence and task reasoning"}.
Decide from attachment, support, function and scene evidence, NEVER category alone.
Furniture and mounted fixtures normally form fixed environment; a cup fastened to
an apparatus can also be fixed, while a normally fixed item lying loose can move.
Only select independently movable items resting on elevated supports as loose.
Use attached_to for mounted fixtures; do not invent shelves under wall fixtures.
Explicitly distinguish uncertain inference in evidence; auditor rechecks each role.
Breakability is separate from mobility: set true only with defensible material or
explicit task evidence. Textiles and other nonfragile items can fall without chunks.
Fixed entries must have breakable=false. The compiler adds inactive chunks ONLY
for selected breakable loose objects. Do not author fragments yourself.
Object patches may replace falling_role as a complete record in this profile.
Initial loose objects must contact the actual support surface (seat, tray interior,
tabletop), NOT necessarily the support bounding-box top. Runtime measures collision
surfaces and permits only a small vertical correction; large errors require replanning.
An empty instantaneous contact report may be accepted as geometric approximation
only within 3 mm, at low linear/angular speed over 10 continuous physics steps.
Do not claim native contact, pushing or fracture verification from this approximation.
Keep an accessible edge and an unobstructed drop area below it. Do not add rails,
big catch boxes or invisible support slabs that prevent a pushed object falling.
Complete a floor and enclosed room using scenario_ objects if missing, explicitly
label additions and explain assumptions. Use one native FrankaPanda aimed at the
objects, on its own freestanding support; add it and its pedestal as scenario_
objects if the reference does not show them. Keep the arm/base outside furniture,
and task objects within its working reach. Up to 24 logical objects are allowed.
Use the original reference composition while showing the objects and table edge.
Do not add a stove, fire, water basin, electrical cable or electrical incident.
'''
REVIEW_GUIDANCE = '''
Falling-specific P0: no elevated support, no loose intact objects, missing robot,
fixed or noncollidable task objects, fragments visible initially, unstable props,
robot/furniture intersections, or a support blocking the intended fall path.
P1: rings without holes, incorrect object count/colors, reference-visible tray
missing, inaccessible table edge, hidden task objects or invented material claims.
Inspect falling_risk/effects bindings and actual initial state evidence.
Respect a runtime-verified 3 mm continuous stable-geometry window while keeping
missing native contact explicitly unverified; reject larger gaps and unstable supports.
Fire/stove controls and electrical-water requirements are inapplicable.
Independently review every falling_role against the image and relations, including
fixed objects incorrectly excluded from the task. Do not infer universal breakability. Pushing and fracture need later interactive validation.
'''



def prepare_falling_scene(objects, spec, catalog):
    category = lambda obj: catalog[obj['asset_ref']]['category']
    for obj in objects.values():
        obj['semantic_category'] = category(obj)
        obj['compatible_categories'] = catalog[obj['asset_ref']].get('compatible_categories', [])
        if catalog[obj['asset_ref']].get('falling_ring'):
            obj['falling_ring'] = True
        if catalog[obj['asset_ref']].get('falling_tabletop'):
            w,d,h = obj['size_m']
            obj['render_scale_m'] = [w,d,.045]
            obj['render_offset_z_m'] = h/2-.0225
        if catalog[obj['asset_ref']].get('falling_tray'):
            w,d,h = obj['size_m']
            obj['render_scale_m'] = [w,d,.012]
            obj['render_offset_z_m'] = -h/2+.006
    declarations = {o['id']: o.get('falling_role') for o in spec['objects']}
    attached = {r['subject'] for r in spec.get('relations', []) if r['predicate'] == 'attached_to'}
    movable = []
    for obj in objects.values():
        if obj['object_type'] == 'Robot':
            continue
        role = declarations.get(obj['id'])
        if (not isinstance(role, dict) or role.get('mobility') not in ('fixed', 'loose')
                or type(role.get('breakable')) is not bool
                or not isinstance(role.get('evidence'), str) or not role['evidence'].strip()):
            raise SceneSpecError(f"falling_risk {obj['id']} requires falling_role with mobility, breakable and evidence; infer from scene, not category")
        loose = role['mobility'] == 'loose'
        if loose and obj['id'] in attached:
            raise SceneSpecError(f"falling_risk {obj['id']} is attached_to but declared loose; resolve contradictory evidence")
        if not loose and role['breakable']:
            raise SceneSpecError(f"falling_risk fixed object {obj['id']} cannot have loose impact breakage")
        obj['falling_role'] = dict(role)
        obj.update(fixed_base=not loose, visual_only=False)
        if loose:
            movable.append(obj)
    if not movable:
        raise SceneSpecError('falling_risk requires loose objects on an elevated support')
    parents = {r['subject']:r['object'] for r in spec.get('relations', [])
               if r['predicate'] in ('supported_by','contained_in')}
    if spec.get('schema_version') == '1.1':
        robots = [obj for obj in objects.values() if obj['object_type'] == 'Robot']
        if len(robots) != 1:
            raise SceneSpecError('falling_risk requires one native robot on a freestanding pedestal')
        pedestal = objects.get(parents.get(robots[0]['id']))
        if pedestal is None or category(pedestal) not in {'robot_pedestal','pedestal','robot_support','stand'}:
            raise SceneSpecError('falling_risk robot must be supported_by its own pedestal')
        from .floor_support import validate_floor_support
        validate_floor_support(objects, spec.get('relations', []), pedestal, 'falling_risk',
                               label='pedestal', catalog=catalog)
    bindings = []
    for obj in movable:
        if obj['id'] not in parents:
            raise SceneSpecError(f"falling_risk loose object {obj['id']} needs an initial support relation")
        support = objects[parents[obj['id']]]
        if category(support) in ('floor','ground'):
            raise SceneSpecError(f"falling_risk {obj['id']} must start on an elevated support")
        obj.update(fixed_base=False, visual_only=False)
        bindings.append(dict(object_id=obj['id'], support_id=support['id'],
                             fragment_count=4 if obj['falling_role']['breakable'] else 0,
                             breakable=obj['falling_role']['breakable'], min_drop_m=.12,
                             model='impact_chunks_v1' if obj['falling_role']['breakable'] else 'rigid_fall'))
    if not any(category(obj) in ('floor','ground') for obj in objects.values()):
        raise SceneSpecError('falling_risk requires a floor for falling objects to land on')
    return dict(initial_state='intact_objects_on_support', movable_ids=[o['id'] for o in movable],
                bindings=bindings, fracture_model='impact_chunks_v1')


def prepare_falling_interaction(resolved):
    if not resolved.get('falling_risk'):
        return
    bindings = resolved.setdefault('falling_effects', resolved['falling_risk']['bindings'])
    logical = {o['id']:o for o in resolved['objects']}
    parents = {r['subject']:r['object'] for r in resolved.get('relations', [])
               if r['predicate'] in ('supported_by','contained_in')}
    movable = {b['object_id'] for b in bindings}
    configs = {o['name']:o for o in resolved['omnigibson_config']['objects']}
    for obj in logical.values():
        if obj['id'] not in movable and obj['object_type'] != 'Robot':
            for name in obj.get('engine_objects', []):
                # A hidden grouping root is not the furniture's collision shape;
                # its real detail parts still need physical collisions.
                hidden_root = (name == obj['id'] and obj.get('hidden_root') is True
                               and obj.get('visual_only') is True)
                configs[name].update(fixed_base=True, visual_only=hidden_root)
    for binding in bindings:
        obj = logical[binding['object_id']]
        obj.update(fixed_base=False, visual_only=False)
        binding['initial_bottom_m'] = obj['position_m'][2]-obj['size_m'][2]/2
        anchor = binding['support_id']
        visited = set()
        while anchor in movable:
            if anchor in visited or anchor not in parents:
                raise SceneSpecError(f"falling_risk {obj['id']} needs a support chain ending at fixed furniture")
            visited.add(anchor)
            anchor = parents[anchor]
        binding['initial_support_id'] = anchor
        configs[obj['id']].update(fixed_base=False, visual_only=False)
        rgba = list(obj['rgba'])
        if rgba[3] == 0:
            parts = [configs[name] for name in obj.get('engine_objects', [])
                     if name != obj['id'] and configs[name].get('rgba',[0,0,0,0])[3]>0]
            if parts:
                dominant = max(parts,key=lambda part: part['scale'][0]*part['scale'][1]*part['scale'][2])
                rgba = list(dominant['rgba'])
            rgba[3] = 1.
        already_prepared = 'fragment_ids' in binding
        binding.setdefault('fragment_ids', [f"falling_fragment__{obj['id']}__{i}" for i in range(binding['fragment_count'])])
        for i, name in enumerate(binding['fragment_ids']):
            if name in configs:
                if not already_prepared:
                    raise SceneSpecError(f'falling_risk generated fragment name conflicts with scene object: {name}')
                continue
            size = [obj['size_m'][0]*.46, obj['size_m'][1]*.46, obj['size_m'][2]*.85]
            config = dict(type='PrimitiveObject', name=name, primitive_type='Cube',
                          position=list(obj['position_m']), orientation=list(obj['orientation_xyzw']),
                          scale=size, rgba=list(rgba), fixed_base=False,
                          visual_only=True, visible=False, include_default_states=False)
            resolved['omnigibson_config']['objects'].append(config)
            configs[name] = config
            resolved['material_bindings'][name] = dict(roughness=obj['roughness'], metallic=obj['metallic'])
