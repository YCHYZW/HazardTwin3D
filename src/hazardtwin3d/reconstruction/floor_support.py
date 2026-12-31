"""Shared geometric floor-contact validation for people and robot pedestals."""
import math

from .schema import SceneSpecError

FLOOR_CONTACT_TOLERANCE_M = .003


def validate_floor_support(objects, relations, obj, profile, label=None, catalog=None):
    """Check contact with exactly one declared floor, independently of world Z.

    This verifies logical geometry, not native mesh contact or stability.
    Positive gaps mean floating; negative gaps mean penetration.
    """
    label = label or obj['id']
    supports = [objects.get(r['object']) for r in relations
                if r['subject'] == obj['id'] and r['predicate'] == 'supported_by']
    def category(support):
        if catalog is not None:
            return catalog[support['asset_ref']]['category']
        return support.get('semantic_category')
    if (len(supports) != 1 or supports[0] is None
            or category(supports[0]) not in {'floor', 'ground'}):
        raise SceneSpecError(f'{profile} {label} must be supported_by exactly one floor')
    floor = supports[0]
    bottom = obj['position_m'][2] - obj['size_m'][2] / 2
    top = floor['position_m'][2] + floor['size_m'][2] / 2
    gap = bottom - top
    if not math.isfinite(gap) or abs(gap) > FLOOR_CONTACT_TOLERANCE_M + 1e-9:
        raise SceneSpecError(f"{profile} {label} must rest on the floor {floor['id']}: "
                             f'gap {gap:.6f} m exceeds 0.003 m tolerance '
                             '(positive = floating, negative = penetration)')
    return {'object_id': obj['id'], 'support_id': floor['id'],
            'object_bottom_m': bottom, 'floor_top_m': top, 'gap_m': gap,
            'tolerance_m': FLOOR_CONTACT_TOLERANCE_M, 'passed': True,
            'method': 'declared_floor_logical_geometry', 'native_contact_verified': False}
