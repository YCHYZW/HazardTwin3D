"""Reviewed electrical-appliance manipulation policies.

The category selects one execution mode and a semantic contact region. Individual scenes persist the
selected policy together with the dataset model so runtime code never has to
infer appliance identity from a translated instruction or a misleading object
name.  Native appliance joints are fixed at load time, while the object root
remains dynamic.
"""
from copy import deepcopy


MAX_JAW_OPENING_M = 0.075


_COMMON = dict(
    rigid_connection="all_native_joints_fixed",
    root_mobility="dynamic",
    trial_lift_m=0.03,
    max_jaw_opening_m=MAX_JAW_OPENING_M,
    max_grasp_candidates=10,
)


CATEGORY_POLICIES = {
    "electric_kettle": dict(
        grasp_class="load_bearing_handle",
        preferred_parts=["main_handle", "container_handle", "rigid_body_neck"],
        forbidden_parts=["lid", "switch", "spout", "power_base"],
        candidate_templates=["top_handle", "side_handle", "structural_neck"],
    ),
    "iron": dict(
        grasp_class="load_bearing_handle",
        preferred_parts=["main_handle", "fixed_handle_bridge"],
        forbidden_parts=["temperature_dial", "cord", "soleplate"],
        candidate_templates=["top_handle", "side_handle"],
    ),
    "hair_dryer": dict(
        grasp_class="load_bearing_handle",
        preferred_parts=["main_handle", "fixed_body_neck"],
        forbidden_parts=["cord", "nozzle", "switch"],
        candidate_templates=["side_handle", "structural_neck"],
    ),
    "rice_cooker": dict(
        grasp_class="conditional_carry_handle",
        preferred_parts=["carry_handle", "fixed_side_handle", "lower_body_rim"],
        forbidden_parts=["lid_knob", "lid", "inner_pot"],
        candidate_templates=["top_handle", "side_handle", "base_frame"],
    ),
    "pressure_cooker": dict(
        grasp_class="conditional_carry_handle",
        preferred_parts=["fixed_side_handle", "locked_lid_handle", "lower_body_rim"],
        forbidden_parts=["valve", "unlocked_lid", "inner_pot"],
        candidate_templates=["side_handle", "top_handle", "base_frame"],
    ),
    "waffle_maker": dict(
        grasp_class="latched_handle_or_base",
        preferred_parts=["latched_upper_handle", "lower_fixed_handle", "base_frame"],
        forbidden_parts=["unlatched_lid", "movable_hinge"],
        candidate_templates=["side_handle", "top_handle", "base_frame"],
    ),
    "electric_mixer": dict(
        grasp_class="fixed_structural_neck",
        preferred_parts=["fixed_column", "rear_motor_head", "body_neck"],
        forbidden_parts=["beater", "bowl", "tilt_release", "front_tool_head"],
        candidate_templates=["structural_neck", "side_handle", "base_frame"],
    ),
    "blender": dict(
        grasp_class="fixed_motor_housing",
        preferred_parts=["motor_base_neck", "fixed_motor_housing", "base_frame"],
        forbidden_parts=["jar", "jar_handle", "glass", "lid", "blade"],
        candidate_templates=["structural_neck", "base_frame", "body_edge"],
    ),
    "food_processor": dict(
        grasp_class="fixed_motor_housing",
        preferred_parts=["motor_base_neck", "fixed_motor_housing", "base_frame"],
        forbidden_parts=["container", "container_handle", "lid", "blade"],
        candidate_templates=["structural_neck", "base_frame", "body_edge"],
    ),
    "juicer": dict(
        grasp_class="fixed_motor_housing",
        preferred_parts=["motor_base_neck", "fixed_motor_housing", "base_frame"],
        forbidden_parts=["reamer", "filter", "container", "lid"],
        candidate_templates=["structural_neck", "base_frame", "body_edge"],
    ),
    "coffee_maker": dict(
        grasp_class="fixed_rear_column",
        preferred_parts=["rear_column", "fixed_body_waist", "base_frame"],
        forbidden_parts=["carafe", "carafe_handle", "water_tank", "drip_tray", "brew_head"],
        candidate_templates=["structural_neck", "body_edge", "base_frame"],
    ),
    "espresso_machine": dict(
        grasp_class="fixed_rear_column",
        preferred_parts=["rear_housing", "fixed_body_waist", "base_frame"],
        forbidden_parts=["portafilter", "steam_wand", "water_tank", "drip_tray"],
        candidate_templates=["structural_neck", "body_edge", "base_frame"],
    ),
    "electric_fan": dict(
        grasp_class="carry_handle_or_motor_housing",
        preferred_parts=["carry_handle", "rear_motor_housing", "fixed_column"],
        forbidden_parts=["rotor", "fan_guard", "tilt_joint", "cord"],
        candidate_templates=["top_handle", "side_handle", "structural_neck"],
    ),
    "toaster": dict(
        grasp_class="fixed_body_edge",
        preferred_parts=["central_fixed_divider", "fixed_side_frame", "lower_body_rim", "base_frame"],
        forbidden_parts=["control_lever", "cord", "removable_bread_rack"],
        candidate_templates=["body_edge", "base_frame"],
    ),
    "microwave": dict(
        grasp_class="fixed_chassis_only",
        preferred_parts=["lower_chassis_lip", "rear_fixed_frame", "base_frame"],
        forbidden_parts=["door_handle", "door", "glass", "control_panel"],
        candidate_templates=["base_frame", "body_edge"],
    ),
    "toaster_oven": dict(
        grasp_class="fixed_chassis_only",
        preferred_parts=["lower_chassis_lip", "rear_fixed_frame", "base_frame"],
        forbidden_parts=["door_handle", "door", "window", "rack"],
        candidate_templates=["base_frame", "body_edge"],
    ),
    "laptop": dict(
        grasp_class="closed_chassis_edge",
        preferred_parts=["closed_base_edge", "fixed_chassis_corner"],
        forbidden_parts=["display_edge", "keyboard_keys", "hinge_only"],
        candidate_templates=["body_edge", "base_frame"],
    ),
    "water_dispenser": dict(
        grasp_class="fixed_chassis_only",
        preferred_parts=["rear_fixed_frame", "side_chassis_edge", "base_frame"],
        forbidden_parts=["tap", "bottle", "drip_tray", "control_lever"],
        candidate_templates=["body_edge", "base_frame"],
    ),
}


# Fixed before recording, by the actual substituted asset category. These
# categories have usable handles or fixed grasp regions in the current assets.
# Toasters use the fixed divider between their slots, verified in simulation.
CATEGORY_EXECUTION_MODES = {
    'electric_kettle':'grasp', 'iron':'grasp', 'hair_dryer':'grasp',
    'rice_cooker':'grasp', 'pressure_cooker':'grasp', 'waffle_maker':'grasp',
    'electric_fan':'grasp', 'toaster':'grasp',
    'electric_mixer':'push', 'blender':'push', 'food_processor':'push',
    'juicer':'push', 'coffee_maker':'push', 'espresso_machine':'push',
    'microwave':'push', 'toaster_oven':'push',
    'laptop':'push', 'water_dispenser':'push',
}


def execution_policy(category, override=None):
    if category not in CATEGORY_EXECUTION_MODES:
        raise ValueError('Unclassified electrical appliance category: '+str(category))
    mode=(override or {}).get('mode',CATEGORY_EXECUTION_MODES[category])
    if mode not in ('grasp','push'):
        raise ValueError('Electrical scene override must select grasp or push')
    return dict(execution_mode=mode, execution_policy='scene_repair_override_v1' if override else 'appliance_category_v1',
                execution_reason=(override or {}).get('reason') or ('fixed_model_grasp' if mode=='grasp' else 'push_fixed_body'),
                strategy_order=['local_grasp' if mode=='grasp' else 'push'],fallback_strategy=None,
                grasp_constraint='contact_fixed_joint' if mode=='grasp' else None,
                requires_bilateral_contact=mode=='grasp',requires_trial_lift=mode=='grasp')


def profile_for(category, model, target_object_id, *, override=None):
    """Return a complete, JSON-serializable per-instance profile."""
    policy = CATEGORY_POLICIES.get(category, dict(
        grasp_class="fixed_structural_shell",
        preferred_parts=["fixed_body_neck", "body_edge", "base_frame"],
        forbidden_parts=["cord", "button", "detachable_accessory"],
        candidate_templates=["structural_neck", "body_edge", "base_frame"],
    ))
    profile = {
        "version": 1,
        "target_object_id": target_object_id,
        "appliance_category": category,
        "dataset_model": model,
        **deepcopy(_COMMON),
        **deepcopy(policy),
        **execution_policy(category,override),
    }
    from hazardtwin3d.evaluation.electrical_fixed_grasps import model_grasp
    fixed = model_grasp(category, model)
    if fixed is not None:
        profile.update(version=2, fixed_grasp_model_key=f'{category}/{model}',
                       fixed_grasp=fixed, max_grasp_candidates=1,
                       candidate_templates=[])
    return profile


def supported_categories():
    return tuple(sorted(CATEGORY_POLICIES))
