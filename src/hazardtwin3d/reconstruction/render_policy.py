"""Shared shadow switch for every scene profile and rendering entry point."""
import os
import math
from copy import deepcopy
from .fire_effects import edit_visual_usd

FLOOR_WALL_MIN_RGB_DISTANCE = .45
FLOOR_WALL_MIN_LUMA_DISTANCE = .20


def colors_distinct(left, right):
    luma = lambda rgb: sum(v*w for v,w in zip(rgb, (.2126,.7152,.0722)))
    return (math.dist(left, right) >= FLOOR_WALL_MIN_RGB_DISTANCE
            and abs(luma(left)-luma(right)) >= FLOOR_WALL_MIN_LUMA_DISTANCE)


def configure_floor_rendering(resolved):
    """Keep the physical safety plane but hide it beneath an authored floor."""
    if any(o.get('semantic_category') in {'floor','ground'} for o in resolved.get('objects', [])):
        resolved['omnigibson_config']['scene']['floor_plane_visible'] = False


def separate_floor_wall_colors(objects, catalog):
    """Adjust ambiguous floor colors before engine configs are built, for all profiles."""
    walls=[];floors=[]
    for obj in objects.values():
        category=catalog[obj['asset_ref']]['category']
        if category=='wall':
            walls.extend([color[:3] for color in [obj['rgba']]+[p['rgba'] for p in obj['detail_parts']] if color[3]>0])
        elif category in {'floor','ground'}:
            floors.append(obj)
    changes=[]
    if not walls:return changes
    palette=[[.32,.29,.25],[.88,.90,.91],[.48,.55,.62],[.62,.48,.34],
             [.10,.12,.14],[.75,.65,.50],[.30,.42,.48]]
    valid_palette=[rgb for rgb in palette if all(colors_distinct(rgb,w) for w in walls)]
    for obj in floors:
        # Copy details so adjusting an instance never mutates the shared catalog.
        obj['detail_parts']=deepcopy(obj['detail_parts'])
        for part in [obj]+obj['detail_parts']:
            rgba=part['rgba']
            if rgba[3]<=0 or all(colors_distinct(rgba[:3],w) for w in walls):
                continue
            replacement = min(valid_palette, key=lambda rgb: math.dist(rgb, rgba[:3])) if valid_palette else None
            if replacement is None:
                from .schema import SceneSpecError
                raise SceneSpecError('Floor and wall colors are too similar to all available floor shades; simplify the wall palette to provide clear floor/wall contrast')
            new=[*replacement,rgba[3]]
            part['rgba']=new
            changes.append({'object_id':obj['id'],'part_id':part.get('id'),
                            'previous_rgba':list(rgba),'effective_rgba':new,
                            'reason':'Shared floor/wall color separation'})
    return changes


def get_render_settings(resolved=None):
    value = os.environ.get('ENABLE_SHADOWS')
    if value is not None:
        if value not in ('0', '1'):
            raise ValueError('ENABLE_SHADOWS must be 0 (off) or 1 (on)')
        enabled = value == '1'
    else:
        enabled = bool((resolved or {}).get('render_settings', {}).get('shadows', False))
    return {'shadows': enabled, 'ambient_occlusion': enabled}


def render_guidance():
    separation='''
Universal user setting for ALL profiles: floors and walls must have visibly
different colors, not identical or nearly identical white/gray surfaces. Use
explicit appearance.rgba; preserve wall color and choose a distinct floor shade
when reference colors are ambiguous. Prefer matte walls and a darker gray/brown
floor with a clear brightness difference, rather than two equally bright hues.
The compiler enforces floor/wall RGB and brightness separation across all profiles and
records its appearance adjustments. Label reference overrides as assumptions.
Universal reference-relative color requirement for ALL six hazard categories:
preserve the original image's hue, material identity and relative color ordering,
but render colors slightly deeper and richer instead of pale or washed out.
For colored surfaces, use a modest starting adjustment of approximately 10-15%
lower color brightness and 10-20% higher saturation relative to the estimated
reference base color, then judge the actual rendered result. These are artistic
targets, not measured reference values or a mandatory transform for every asset.
Use explicit appearance.rgba on supported assets; keep alpha=1 for opaque surfaces.
Preserve whites/light neutrals and skin tones with restrained adjustments; do not
turn white cabinetry gray, change skin hue, crush blacks or recolor native textures.
Keep wood, blue/teal surfaces, painted furniture and floors recognizably faithful
to the reference, with stronger readable color separation. Do not replace the
reference palette with arbitrary vivid colors. Check effective lighting/exposure
before repeatedly darkening materials: excessive illumination and clipped
highlights can wash out otherwise correct colors. Adjust supported lighting
fields: skybox_intensity (0-2000) controls the actual environment DomeLight;
exposure (-10 to 10 stops) scales all loaded lights, while intensity controls
the key light. Inspect runtime render_settings.effective_lights to confirm
the applied values; unknown lighting fields are rejected. Adjust values
conservatively while keeping the room and task objects readable.
During visual review, compare actual scene.png against the reference; flag
materially faded colors or excessive exposure and request concrete appearance
or lighting corrections. The user's slight deepening is intentional and should
not itself count as a reference mismatch. Preserve vivid hazard effect colors.
hazard_effect.png and hazard_effect_detail_*.png are isolated synthetic effect
demonstrations; hazard_preview.json records temporary preview state. They are
not the initial scene or evidence of successful manipulation/native triggering.
Evaluate initial state using scene.png and saved initial physical/effect states.
Hazard effect previews are OPTIONAL for acceptance across all six categories.
Missing preview images, preview rendering errors and preview restoration failures
are documented limitations, not reasons to reject an otherwise valid base scene.
Use the base scene render, saved pre-preview scene/effect state and initial runtime
checks for acceptance. Never claim successful effect rendering or restoration when
hazard_preview.status is failed. Base scene rendering and task checks must pass.
'''
    if get_render_settings()['shadows']:
        return separation+'\nRendering uses cast shadows and ambient occlusion; keep lighting and scene geometry readable.\n'
    return separation+'''
User rendering requirement for ALL scene profiles: no cast shadows or ambient
occlusion. The shared renderer disables these globally. Preserve readable lighting,
material colors, highlights and geometry. Do not add dark meshes/textures to imitate
reference shadows, and do not treat intentionally absent shadows as fidelity defects.
'''


def vray_texture_levels(appearance):
    """Keep native albedo detail when tinting a retrieved mesh."""
    levels = [('glossiness_texture', round(255 * (1 - appearance['roughness']))),
              ('metalness_texture', round(255 * appearance['metallic']))]
    if not appearance.get('preserve_native_diffuse', False):
        levels.insert(0, ('diffuse_texture', 255))
    return levels


def material_tint(appearance, native_color):
    tint = appearance.get('diffuse_rgba', [1, 1, 1])[:3]
    if appearance.get('preserve_native_diffuse', False) and native_color is not None:
        return [float(native_color[i]) * tint[i] for i in range(3)]
    return tint


def apply_non_vray_appearance(material, appearance, vector):
    """Only OmniPBR exposes the PBR color API; preserve other native shaders.

    An object-level opaque tint must not overwrite its glass/transmission
    submaterials. Unknown presets likewise retain their native appearance.
    """
    if material.mtl_name != 'OmniPBR':
        return {'material_type': material.mtl_name, 'status': 'preserved_native',
                'reason': 'Generic PBR overrides do not apply to this shader'}
    if 'diffuse_rgba' in appearance:
        if not appearance.get('preserve_native_diffuse', False):
            material.diffuse_texture = ''
        material.diffuse_color_constant = vector(material_tint(appearance, material.diffuse_color_constant))
    # These are MDL inputs, not Python properties on current MaterialPrim.
    material.set_input(inp='reflection_roughness_texture_influence', val=0.0)
    material.set_input(inp='reflection_roughness_constant', val=float(appearance['roughness']))
    material.set_input(inp='metallic_texture_influence', val=0.0)
    material.set_input(inp='metallic_constant', val=float(appearance['metallic']))
    return {'material_type': material.mtl_name, 'status': 'applied'}


def apply_render_policy(og, resolved=None):
    """Call after Environment creation, since OG initializes renderer defaults there."""
    import omnigibson.lazy as lazy
    policy = get_render_settings(resolved)
    settings = lazy.carb.settings.get_settings()
    settings.set_bool('/rtx/shadows/enabled', policy['shadows'])
    settings.set_bool('/rtx/ambientOcclusion/enabled', policy['ambient_occlusion'])
    paths = []
    effective_lights = []
    lighting = (resolved or {}).get('lighting') or {}
    skybox_count = 0
    with edit_visual_usd(og.sim):
        for prim in og.sim.stage.Traverse():
            if prim.HasAPI(lazy.pxr.UsdLux.LightAPI):
                lazy.pxr.UsdLux.ShadowAPI.Apply(prim).CreateShadowEnableAttr(policy['shadows'])
                paths.append(str(prim.GetPath()))
                light = lazy.pxr.UsdLux.LightAPI(prim)
                is_skybox = prim.IsA(lazy.pxr.UsdLux.DomeLight)
                if is_skybox:
                    skybox_count += 1
                    if 'skybox_intensity' in lighting:
                        light.CreateIntensityAttr(float(lighting['skybox_intensity']))
                # USD light exposure is measured in stops, and affects both
                # environment and key lights without undocumented RTX settings.
                if 'exposure' in lighting:
                    light.CreateExposureAttr(float(lighting['exposure']))
                effective_lights.append({'path': str(prim.GetPath()), 'is_environment': is_skybox,
                                         'intensity': light.GetIntensityAttr().Get(),
                                         'exposure': light.GetExposureAttr().Get()})
    if 'skybox_intensity' in lighting and not skybox_count:
        raise RuntimeError('skybox_intensity requested but no environment DomeLight was loaded')
    return {**policy, 'configured_lights': paths, 'effective_lights': effective_lights,
            'pixel_visibility_verified': False}
