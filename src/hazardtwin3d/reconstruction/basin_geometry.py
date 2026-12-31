"""Shared hollow basin geometry for water-related task profiles."""
from .schema import SceneSpecError


def prepare_full_basin(sink, waters, relations, clearance_m=.01, profile='electrical_hazard'):
    w, d, h = sink['size_m']
    if min(w, d) < .15 or h < .08 or sink['object_type'] != 'PrimitiveObject':
        raise SceneSpecError(f'{profile} sink requires an open primitive basin at least 0.15 m wide and 0.08 m deep')
    contained = [o for o in waters if {'subject': o['id'], 'predicate': 'contained_in', 'object': sink['id']} in relations]
    if len(contained) != 1:
        raise SceneSpecError(f'{profile} requires exactly one water surface contained_in each sink')
    water = contained[0]
    t = .012
    sink['render_scale_m'] = [w, d, t]
    sink['render_offset_z_m'] = -h/2 + t/2
    sink['detail_parts'] = []
    for name, size, offset in [
        ('left', [t/w,1,1],[-.5+t/(2*w),0,0]),
        ('right',[t/w,1,1],[.5-t/(2*w),0,0]),
        ('back',[1,t/d,1],[0,.5-t/(2*d),0]),
        ('front',[1,t/d,1],[0,-.5+t/(2*d),0])]:
        sink['detail_parts'].append(dict(id=name,primitive_type='Cube',size_ratio=size,
            offset_ratio=offset,rgba=sink['rgba'],roughness=sink['roughness'],metallic=sink['metallic']))
    water['size_m'] = [w-2*t, d-2*t, .006]
    water['position_m'] = [*sink['position_m'][:2], sink['position_m'][2]+h/2-clearance_m-.003]
    water['orientation_xyzw'] = list(sink['orientation_xyzw'])
    water['visual_only'] = True
    return water
