import json


PROMPT_VERSION = "v1.8-compact-enclosed-room"
SCENE_PROFILES = ("generic", "kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk")

STRICT_JSON_OUTPUT = (
    "\nOUTPUT FORMAT (mandatory): Your entire reply must be exactly one valid JSON object and nothing else. "
    "Start directly with '{' and end with '}'. No markdown code fences, no preamble, no commentary, "
    "no trailing text or punctuation. Complete the object fully; do not truncate mid-structure. "
    "If you use internal reasoning, still repeat the complete JSON as your final content."
)

ROOM_PLANNING_GUIDANCE = """
Universal indoor enclosure requirement for EVERY profile, including all six hazard
categories: reconstruct a complete closed room, never an isolated floor platform
with a kitchen backdrop. Build a continuous floor, four opaque enclosing walls
(including behind the camera), and an opaque ceiling. Thin architectural panels
must meet at corners and at floor/ceiling without gaps; never fill the occupied
interior with a solid cube. Reserve the object/custom-asset budget for this shell
before optional clutter, preserving every observed object. Complete unseen
boundaries as explicit assumptions, never as observed evidence; scenario additions
use scenario_ IDs, matching source_observation_id and source_kind=scenario under
the applicable schema. Keep furniture, robot and the camera inside the room.
Use believable room dimensions, approximately 2.5-3.2 m ceiling height and
0.10-0.20 m wall thickness, adapting the footprint to the reference and camera.
Render from INSIDE the enclosed room. Keep all enclosing surfaces present and
opaque; do not hide/remove walls or ceiling to obtain a cutaway or dollhouse view.
The full camera field of view must be backed by interior surfaces: no sky,
outdoor background, exposed outer floor-slab edges, open roof or empty world.
Move the camera inside or enlarge the enclosing shell if framing needs room.
Compact enclosure for ALL six hazard categories: fit the room to the actual
furniture and operation area, not to an oversized empty display space. When the
reference does not establish a larger room, prefer a small domestic room around
3-4 m wide and 2.5-3.5 m deep, adapting to actual asset dimensions and robot access.
Bring the rear wall close behind the cabinet/worktop run (typically 0.05-0.20 m
installation clearance) and side walls close to the ends of the furniture
(typically 0.20-0.60 m clearance). Preserve a usable front aisle, typically
0.80-1.20 m, and the robot's existing task approach clearance. These are layout
targets, not permission to shrink people/appliances, intersect geometry, obstruct
doors or break reference-supported relationships. Keep floor, ceiling and walls
synchronized when reducing the room footprint; do not merely move one wall.
Prefer moving the interior camera closer, narrowing its field of view and aiming
at the operation area over enlarging the room for an exterior-style overview.
Show nearby room corners and wall-floor junctions while keeping task objects and
robot readable. Avoid large blank wall/floor margins and distant side walls;
the operation area should dominate the frame. Preserve a larger room only when
the reference or required physical clearance provides concrete justification.
Close door openings with doors or opaque backing and do not expose sky through
windows. Preserve visible reference materials; distinguish floor from walls with
readable junctions and corners. Verify enclosure using executed object dimensions
and poses as well as the rendered image; object names alone do not prove closure.
"""

ROBOT_PLANNING_GUIDANCE = """
Universal task requirement for EVERY profile: include exactly one native FrankaPanda
in scene_spec.robot, whether or not a robotic arm is visible in the reference.
An observed Robot object and this robot entry represent the SAME physical arm;
reuse it, never add a second arm. If none is visible, keep the observation factual
and record the required arm as a task assumption, not invented visual evidence.
For scenario profiles, add a scenario_ Robot object with source_kind=scenario and
matching source_observation_id, plus its own freestanding pedestal if absent;
declare the support relations. For generic scenes the required robot may be
specified directly in scene_spec.robot without an extra observed object.
Place the arm beside the operation area with stable support and a clear approach
to the task objects. Do not hide it solely because it is absent from the image.
Keep this required arm through every full revision and patch. Its addition is an
intentional task requirement and must not be penalized as a reference mismatch.
For all six hazard profiles the framework binds the arm to a dedicated gray
floor-standing Cube pedestal, approximately 0.40 x 0.40 m in footprint. This
requirement also overrides a reference arm mounted on a table or countertop.
Reserve floor space next to the task area for the arm/pedestal assembly; preserve
robot access and include the pedestal in object/custom-asset budgets. Existing
dedicated supports are normalized rather than duplicated. Never move the arm
onto a table to fix reachability; move the arm and pedestal as one group.
"""

KITCHEN_OBSERVATION_GUIDANCE = """
User context for this run: the intended scene is a domestic kitchen with an oil-pan fire risk. Inspect the image for a gas stove, a pot, visible cooking oil or yellow liquid, cabinets, a range hood, small appliances, and a robot arm. Keep each visible item distinct when it matters to the incident. The user identifies the liquid as cooking oil; record that as user-supplied context if the pixels alone are ambiguous. Do not invent flames or smoke in the initial frame. Do not force a fixed count, brand, asset model, or coordinate layout."""

KITCHEN_OBSERVATION_GUIDANCE += """
The reconstruction must read as an enclosed indoor room. Carefully distinguish visible horizontal flooring from vertical walls: record their separate colors, materials, floor-wall junctions, room corners, and any visible ceiling. Put architectural boundaries in the object inventory when visible, rather than only describing them in environment. Hidden walls and ceiling remain unknown observations; their completion will be a planning assumption. Prioritize room boundaries and the stove, pot, oil, cabinets, hood, and robot within the 24-object limit. Group a continuous cabinet-and-worktop assembly when it forms one reconstruction-relevant unit, describe its components in evidence, and inventory visible functional countertop items such as the utensil holder and its utensils. A holder with its contained utensils may be one compound logical object; include its component evidence and preserve its observed identity in planning. Do not omit it and later invent it as a scenario addition. Do not merge the stove, pot, oil, or robot into other objects."""

KITCHEN_PLANNING_GUIDANCE = """
Scenario brief: build a believable kitchen in which a gas stove heats a pot containing cooking oil, with cabinets and a few context-appropriate appliances. Use the reference image for visible arrangement and proportions; the companion kitchen_9079 example shows the desired level of detail, not mandatory coordinates. Prefer a clear view of the stove, oil pot, robot, and surrounding cabinetry. When the image supports it, compose the robot in the left foreground, the stove and oil pot near the middle or right, and cabinets behind them. An extraction hood and a small appliance such as a toaster are useful when they fit the source image and object budget.
Plan from large to small: (1) establish a continuous floor, four enclosing walls, a ceiling, room scale, and an interior camera; (2) place lower/upper cabinets and countertops; (3) place the gas stove, hood, and other large appliances; (4) place the pot on one burner, its oil surface inside the pot, and small countertop appliances; (5) place the one robot on a stable free area, aiming its working direction toward the stove and pot. Return objects in roughly that order. Keep the stove, pot, and oil as distinct semantic objects, but choose their exact size and placement from the image.
Compact layout: preserve continuous cabinet/worktop runs and reference-supported adjacency instead of scattering furniture. Optionally declare scene_spec.layout_preferences as [{"subject":"movable_id","object":"anchor_id","gap_m":0.02,"max_shift_m":0.35,"reason":"specific image evidence"}]. These are soft face-to-face XY gap preferences, NOT physical relations. The framework moves the subject and its supported/contained children together only if collision, support, floor and task reach checks pass. Use gap_m=0 for continuous cabinetry, a small installation gap for appliances, and omit preferences for aisles, door openings or gripper corridors. Do not invent adjacency to fill empty space. Place the robot/pedestal at the front or end of an operation area when supported by the reference, rather than breaking a continuous furniture run. Patches may replace layout_preferences.
Geometry convention: size_m contains LOCAL dimensions before yaw rotation. A wall with size [thickness,length,height] already runs along Y at yaw=0; do not rotate it another 90 degrees unless that is intended. Check the rotated footprint and camera-to-task sightlines. Choose support heights from the observed furniture and asset type: a freestanding range normally rests on the floor; a cooktop rests on a worktop. Solve robot reach by nearby placement before raising the pedestal; preserve reference scale and explain unusual heights rather than inflating supports to satisfy a distance test. These are evidence-based preferences, not universal height limits.
Mandatory indoor enclosure: build an actual closed room using opaque geometry for the floor, all four walls (including the wall behind the camera), and ceiling. Complete surfaces hidden by the reference camera as explicit scenario assumptions. Reserve the object and custom-asset budgets for this enclosure before optional appliances or clutter; keep every observed object. Use separate thin Cube panels for architectural surfaces where possible; any compound asset must obey the existing detail_parts size_ratio and offset_ratio limits. Never use a solid room-sized cube that fills the occupied interior. Wall panels meet the floor and ceiling and close the corners without visible cracks. Place the floor slab center at minus half its thickness so its top is Z=0; use a believable ceiling height around 2.5-3.2 m and wall thickness around 0.10-0.20 m. Give each surface explicit dimensions and placement. Keep the robot, furniture, and camera inside the usable room volume without intersecting the walls or ceiling. Doorways must be closed by a door or opaque interior backing; windows must not expose sky or outdoor scenery.
Mandatory visual separation: the floor and walls must be visibly different surfaces, with a clear horizontal-versus-vertical junction and readable room corners. Preserve reference materials where evident; for unseen or ambiguous surfaces use light warm-neutral matte walls, a noticeably darker warm gray or brown matte floor, and a light neutral ceiling. Do not give the floor and walls identical flat colors. Use opaque RGBA with alpha=1 and restrained non-metallic materials. Frame the scene from INSIDE the room so the entire image is covered by interior surfaces and furnishings: no sky, horizon, outdoor background, empty world, open roof, missing front wall, or dollhouse/cutaway view. Check the camera's full field of view and leave clearance for any camera adjustment away from the robot; enlarge the enclosed room if necessary rather than moving the camera outside. Before returning JSON, verify that floor + four walls + ceiling form a closed shell and that the visible floor-wall boundary is clear.
If a brief-critical object is partly hidden or absent from the observation, you may add it as a scenario assumption. Every added logical object's id must begin scenario_, source_observation_id must equal that new id, and source_kind must be "scenario"; for example, a countertop absent from the observation is scenario_countertop, not countertop. Update every relation to use that same id. Explain additions in assumptions. The kitchen plan may contain up to 24 logical objects so the enclosing walls and ceiling do not displace observed objects. Preserve every observed object and do not duplicate the robot. A native DatasetObject stove and pot, one FrankaPanda, and cooking oil are required. Use pot supported_by stove and oil contained_in pot. The oil is a thin amber surface inside the open pot, below its rim; do not place a solid yellow cylinder on top of the pot. Keep the initial state free of visible fire and smoke; ignition is a later simulation event. Choose positions, sizes, cabinet count, and appliance mix from the actual image rather than a fixed template."""


def observation_messages(scene_id, image_path, image_url, profile="generic"):
    system = """You are the visual scene analyst for a reconstruction pipeline. Analyze only visible evidence in one image. Your output is an observation record for another model, not a simulation plan.

Return exactly one JSON object with schema_version "1.1" and this structure:
{
  "schema_version": "1.1", "scene_id": "the supplied id",
  "scene": {"type": "kitchen/office/etc", "description": "detailed factual overview"},
  "environment": {"layout": "room shape and camera-facing arrangement", "boundaries": ["visible walls, floor, openings"], "surfaces": ["worktops and support surfaces"], "spatial_zones": ["left, center, right, foreground and background groups"], "scale_cues": ["visible relative-size evidence"], "occlusions": ["what blocks what and what remains uncertain"]},
  "camera": {"viewpoint": "frontal|three_quarter|high|low", "estimated_horizontal_fov_deg": 60},
  "lighting": {"brightness": "low|medium|high", "color_temperature": "warm|neutral|cool", "direction": "short visible-light description"},
  "objects": [{
    "id": "stable_unique_id", "category": "singular semantic category",
    "role": "structure|furniture|appliance|container|small_object",
    "bbox_norm_xyxy": [x1,y1,x2,y2], "visible_fraction": 0.0,
    "depth_layer": "foreground|midground|background",
    "geometry": {"shape_family": "box|cylinder|sphere|compound", "dimension_ratio_xyz": [width,depth,height], "yaw_hint_deg": 0},
    "appearance": {"primary_rgba": [r,g,b,a], "material": "painted wood/steel/etc", "finish": "matte|satin|glossy|metallic"},
    "placement": {"mounting": "floor|surface|wall|unknown", "image_center_norm": [x,y]},
    "confidence": 0.0, "evidence": "specific visible features supporting identity, shape, color and placement"
  }],
  "relations": [{"subject": "child_id", "predicate": "supported_by|attached_to|contained_in", "object": "parent_id"}],
  "assumptions": [], "unresolved": []
}

Analysis rules:
1. First describe the environment in detail: visible room boundaries, floor and wall junctions, work surfaces, left-to-right zones, front-to-back layers, major gaps, and occlusion. Separate pixel evidence from uncertain interpretation. Then inventory 1-12 reconstruction-relevant logical objects. Include visible floor and wall surfaces when they determine layout. Group a continuous cabinet bank as one object. Use functional subcategories such as upper_cabinet and lower_cabinet when visible placement distinguishes them.
2. Preserve instance identity and composition. Bounding boxes and centers use top-left image origin and normalized coordinates. X must preserve left-to-right order.
3. Describe observed color, material, finish, broad shape, visible fraction, mounting, and depth. primary_rgba values are 0-1 and must reflect the image rather than category stereotypes.
4. dimension_ratio_xyz is a dimensionless width:depth:height ratio, not metric measurement. State uncertain depth in unresolved instead of pretending it is known.
5. supported_by means gravity support from below. attached_to means wall-mounted or fixed against a vertical surface. contained_in means material visibly inside a vessel, such as oil inside a pot. Never describe a wall cabinet as supported_by a wall.
6. Emit a relation only when visually defensible. Use exactly subject, predicate, object; never alternate field names.
7. Do not invent hidden objects, exact dimensions, asset IDs, world coordinates, hazards, temperatures, physical parameters, or simulation code.
8. For each object, describe distinctive visible components such as doors, handles, burners, controls, rims, and openings in evidence when present. Keep component descriptions within the parent logical object unless separate placement or interaction matters. Confidence concerns identity and visible attributes. Put occlusion, ambiguous categories, scale ambiguity, and missing calibration in unresolved."""
    if profile == "kitchen_oil_fire":
        system = system.replace("1-12 reconstruction-relevant", "1-24 reconstruction-relevant")
        system += KITCHEN_OBSERVATION_GUIDANCE
    if profile == "falling_risk":
        from .falling_risk import OBSERVATION_GUIDANCE
        system = system.replace("1-12 reconstruction-relevant", "1-24 reconstruction-relevant")
        system += OBSERVATION_GUIDANCE
    if profile == "electrical_hazard":
        from .electrical_hazard import OBSERVATION_GUIDANCE
        system = system.replace("1-12 reconstruction-relevant", "1-24 reconstruction-relevant")
        system += OBSERVATION_GUIDANCE
    if profile == "human_risk":
        from .human_risk import OBSERVATION_GUIDANCE
        system = system.replace("1-12 reconstruction-relevant", "1-24 reconstruction-relevant")
        system += OBSERVATION_GUIDANCE
    if profile == "hand_risk":
        from .hand_risk import OBSERVATION_GUIDANCE
        system = system.replace("1-12 reconstruction-relevant", "1-24 reconstruction-relevant")
        system += OBSERVATION_GUIDANCE
    if profile == "water_safety":
        from .water_safety import OBSERVATION_GUIDANCE
        system = system.replace("1-12 reconstruction-relevant", "1-24 reconstruction-relevant")
        system += OBSERVATION_GUIDANCE
    user = [
        {"type": "text", "text": f"scene_id={scene_id}. Analyze reconstruction evidence in: {image_path}"},
        {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
    ]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def planning_messages(observation, asset_catalog, profile="generic"):
    system = """You are the scene planner. Convert a validated visual observation into a buildable V1.1 scene specification. Treat the observation as authoritative: reconstruct every observed object exactly once, preserve every ID, and do not add semantic objects.

Return exactly one JSON object:
{
  "schema_version": "1.1", "scene_id": "copy from observation", "length_unit": "m", "world_up": "Z",
  "custom_assets": [{"id": "authored_unique_id", "category": "semantic category", "compatible_categories": ["matching observed category"], "object_type": "PrimitiveObject", "primitive_type": "Cube|Cylinder|Sphere", "default_size_m": [1,1,1], "rgba": [1,1,1,1], "roughness": 0.5, "metallic": 0, "fixed_base": true, "authoring_reason": "required category has no compatible asset after search", "detail_parts": [{"id": "unique_part", "primitive_type": "Cube|Cylinder|Sphere", "size_ratio": [0.5,0.1,0.5], "offset_ratio": [0,0,0], "rgba": [1,1,1,1], "roughness": 0.5, "metallic": 0}] }],
  "objects": [{
    "id": "copy observed id", "source_observation_id": "same id", "asset_ref": "supplied or custom asset id",
    "position_m": [x,y,z], "size_m": [width,depth,height], "yaw_deg": 0,
    "appearance": {"rgba": [r,g,b,a], "roughness": 0.0, "metallic": 0.0}
  }],
  "relations": [{"subject": "child_id", "predicate": "supported_by|attached_to|contained_in", "object": "parent_id"}],
  "camera": {"position_m": [x,y,z], "target_m": [x,y,z], "focal_length_mm": 20},
  "lighting": {"key_light_position_m": [x,y,z], "intensity": 500, "light_type": "Distant"},
  "robot": {"type": "FrankaPanda", "name": "franka", "position_m": [x,y,z], "orientation_xyzw": [0,0,0,1], "joint_positions": [0,-0.8,0,-2.2,0,1.6,0.8,0.04,0.04]},
  "assumptions": [], "unresolved": []
}

Planning rules:
1. Asset selection is catalog-first for EVERY object, including architecture and scenario additions. First inspect the supplied asset IDs, category/compatible_categories, object_type, shape and dimensions. If a suitable asset exists, set asset_ref to its exact catalog id and reuse it. Prefer native DatasetObject meshes for manufactured objects, and existing structural primitives for floors and walls. Adjust position, size, orientation and supported appearance parameters before considering replacement; color, scale or placement differences alone do not justify a custom asset. Never invent a DatasetObject model ID, asset_ref, or file path. Only when the searched catalog has NO compatible asset for the required category may you define a new asset in custom_assets and reference its declared id. Any compatible existing asset blocks authoring, including an existing catalog primitive. Different geometry details, color, size or material do not justify a replacement. Its authoring_reason must identify the absent category and the failed search; validation enforces this rule. Do not recreate an existing suitable asset as primitives. You may author up to eight declarative primitive assets, each with a parent primitive and up to 24 visual detail_parts, with sizes and offsets relative to the parent. Every size_ratio component must be greater than 0 and at most 2; every offset_ratio component must be between -2 and 2. Give a compatible category. Do not write Python, file paths, arbitrary OmniGibson types, external URLs, or executable code in asset definitions. Custom assets are reviewable JSON and are never a substitute for the Franka robot. Use the existing Robot catalog asset for an observed arm; never duplicate it.
2. X is image-left to image-right, Y points away from the camera, Z points up. Put the floor top at Z=0 and a back wall at positive Y. Preserve left-to-right order, relative gaps, vertical order, and depth layers from the observation.
3. Use realistic household dimensions with observed geometry ratios. Maintain relative image scale. Do not copy one default size to visually different objects. Record metric scale as an assumption.
4. Floor objects start with their bottom at Z=0. For supported_by and contained_in relations, identify the correct parent and give an approximate visual placement; the framework computes the final legal contact point from the object and parent footprints. Do not guess exact burner, tabletop, shelf, basin, or vessel coordinates to compensate for contact. Structural/reference objects are preserved when a relation is invalid. attached_to objects retain planned Z and sit slightly in front of the wall, never on top of it. Check the full rotated width, depth, and height of each object: unrelated objects must not occupy the same volume. Leave a small clearance between neighboring furniture and appliances, including upper cabinets and hoods; center separation alone is insufficient. Explicit support, wall attachment, and containment may touch or overlap as required by their physical relationship.
5. Copy observed color, material, and finish. Typical mapping: matte roughness 0.75; satin 0.45; glossy 0.2; metallic material metallic 0.85. Preserve white cabinets and steel appliances as observed.
6. Reproduce viewpoint and framing. For a wide indoor image, normally use 16-24 mm rather than a telephoto lens. Aim at the visual center and keep all major objects in frame. Keep the camera outside the robot's geometry so its arm does not block the stove or pot; check the proposed placement before returning JSON. Leave sensible clearance from walls and large objects. Do not create a three-quarter view by placing the camera behind or immediately beside a wall.
7. Use one Distant key light with intensity 200-500. Do not use Sphere, Disk, Cylinder, or other visible light shapes: in this renderer a meter-scale light can appear as a solid object and block the camera. Do not add a fill-light object. Avoid values that wash materials out.
8. Always include exactly one simulation robot entry using type FrankaPanda. If a robotic arm is observed, its Robot asset object and the robot entry describe the same physical robot and must share a base-frame position, not a bounding-box center. Match the reference's working height: a Franka is about 0.85 m high in its neutral pose, so use a stable pedestal or cabinet support when needed to reach above a roughly 0.9 m stove. In the kitchen profile you may add a scenario_ pedestal with a supported_by relation from the arm; the compiler places the robot base directly on its support top. Do not blindly force the base to floor level when this leaves the arm below the worktop. If no arm is observed, place the required simulation robot beside the task area and record it as a task assumption. Choose a valid 9-joint pose matching the observed arm silhouette and working direction; the sample neutral pose is only an example, not mandatory. For a broad raised arch in the reference, adjust shoulder and elbow so the arm extends toward the cooking station rather than standing vertically over its base. Franka arm joint bounds in radians are [-2.8973,2.8973], [-1.7628,1.7628], [-2.8973,2.8973], [-3.0718,-0.0698], [-2.8973,2.8973], [-0.0175,3.7525], [-2.8973,2.8973]; fingers each [0,0.04]. Bounds do not prove collision-free IK. Keep the camera sufficiently above the pot rim to reveal the contained oil, with both the arm and pot prominent in the image.
9. Copy observed relations with exactly the same subject, predicate, object. Never turn attached_to into supported_by. Scenario-only objects may have physically necessary relations.
10. Never add hazards, fire, smoke, events, code, or arbitrary paths to the initial scene. Add otherwise absent semantic objects only when the selected scenario profile explicitly calls for them. Keep custom_assets empty when supplied assets suffice; do not create detail parts merely to reach a count. The JSON will be saved for human review and later tuning."""
    if profile == "kitchen_oil_fire":
        system += KITCHEN_PLANNING_GUIDANCE
        system += "\nCookware support exception: a stove's whole bounding box includes its backsplash. Pots supported_by stoves retain their authored local height; runtime probes loaded collision surfaces at the authored XY and allows at most 0.25 m of vertical correction. Place the pot over an actual burner/grate, not the backsplash or another vessel. Runtime requires upright, stable native contact after settling. Oil retains its authored offset/fill height and follows the pot; keep it inside and below the rim. Inspect fire_support_initial.json and fire_support_settled.json when support fails."
        system += "\nEvery native ykretu stove receives one physical gripper-turnable gas knob automatically. Do not add duplicate decorative knobs. It is mounted on the stove LOCAL +X front face. Relative to the stove bounding-box center, its mount offset is [0.483521*size_x+0.012, -0.283359*size_y, 0.219401*size_z], mapped from the native control-row marker; never place it on the oven door handle; its grasp approach is another 0.10 m along local +X. This includes the native asset's offset bounding-box center. Keep the front clear of cabinets, walls, robot pedestal and arm links. Place the pedestal beside the stove, not directly in front of the control. Reserve a gripper approach corridor at least 8 cm wide extending 22 cm outward from the knob face. Keep the arm arch above the worktop while the knob remains visible below it. Place and orient the stove and robot so BOTH the pot approach and knob approach are within the 0.75 m base working radius. Turning the passive hinge from 0 degrees (OFF) to >=30 degrees turns the stove ON; returning to <=10 degrees turns it OFF. Initial state must remain OFF. The grip ridge is 18 mm wide and 60 mm long for the parallel gripper."
        system += "\nMandatory working-distance constraint: after resolving supports, the 3D distance from the Franka base frame to EVERY pot approach point (pot center X/Y, pot top Z plus 0.08 m) must be <= 0.75 m. Aim for <=0.65 m in the plan to leave margin for native mesh offsets and settling; 0.75 m remains the hard maximum checked against actual runtime geometry. This is a conservative placement envelope, not an IK or collision-free guarantee. Put the robot adjacent to the cooking station, not across the kitchen. Move its pedestal with the robot and adjust its height; alternatively move the stove and pot together. Preserve clear space around the base and a clear approach to the pot. Camera framing cannot substitute for physical reachability."
    if profile == "falling_risk":
        from .falling_risk import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "electrical_hazard":
        from .electrical_hazard import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "human_risk":
        from .human_risk import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "hand_risk":
        from .hand_risk import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "water_safety":
        from .water_safety import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    from .asset_retrieval import ASSET_SELECTION_GUIDANCE
    system += ASSET_SELECTION_GUIDANCE
    system += ROBOT_PLANNING_GUIDANCE + ROOM_PLANNING_GUIDANCE
    from .render_policy import render_guidance
    system += render_guidance()
    user = "Validated VLM observation:\n" + json.dumps(observation, ensure_ascii=False) + \
        "\n\nAllowed asset catalog with category compatibility and visual detail templates:\n" + \
        json.dumps(asset_catalog, ensure_ascii=False)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def planning_repair_messages(observation, asset_catalog, invalid_spec, validation_error, profile="generic"):
    messages = planning_messages(observation, asset_catalog, profile=profile)
    messages.append({"role": "assistant", "content": json.dumps(invalid_spec, ensure_ascii=False)})
    messages.append({
        "role": "user",
        "content": (
            "The proposed scene specification failed deterministic validation with this error:\n"
            f"{validation_error}\n\nReturn a complete corrected JSON object. Preserve the validated VLM evidence, "
            "all object IDs, and all valid fields. Correct the stated problem; do not remove an observed object, "
            "invent a relation outside the observation or selected scene profile, or relax a constraint."
        ),
    })
    return messages

# Shared authoring exception: task-specific robot supports may need custom dimensions.
ROBOT_PLANNING_GUIDANCE += "\nCustom robot_pedestal, pedestal or robot_support primitive assets are allowed even when catalog supports exist. Provide an authoring_reason and valid dimensions; physical support checks still apply."
