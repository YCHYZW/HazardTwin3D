"""Local collision-surface evidence, independent of appliance bounding-box tops."""
import math


def probe_support_surface(bounds, support_bounds, support_paths, ignore_paths, raytest,
                          max_shift_m=.25):
    """Probe the authored XY footprint; never search another object for support.

    Rays start above the parent so an initially embedded prop can be lifted.
    A narrow, roughly level patch must bracket the footprint centre on both
    axes. This is initialization evidence; settled contact is checked separately.
    """
    low, high = bounds
    cx, cy = [(low[i] + high[i]) / 2 for i in (0, 1)]
    radius = min(high[i] - low[i] for i in (0, 1)) * .28
    top = max(support_bounds[1][2], low[2] + max_shift_m) + .03
    bottom = low[2] - max_shift_m - .01

    def belongs(hit, paths):
        return any(str(hit.get(key, '')) == p or str(hit.get(key, '')).startswith(p + '/')
                   for key in ('rigidBody', 'collision') for p in paths)

    samples = []
    for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                   (-.7, -.7), (-.7, .7), (.7, -.7), (.7, .7)):
        x, y = cx + radius * dx, cy + radius * dy
        hits = raytest([x, y, top], [x, y, bottom], only_closest=False)
        hits = sorted((h for h in hits if h.get('hit') and not belongs(h, ignore_paths)),
                      key=lambda h: float(h['distance']))
        hit = hits[0] if hits else None
        valid = bool(hit and belongs(hit, support_paths) and float(hit['normal'][2]) >= .9
                     and abs(float(hit['position'][2]) - low[2]) <= max_shift_m)
        samples.append({'xy_m': [x, y], 'valid': valid,
                        'surface_z_m': float(hit['position'][2]) if hit else None,
                        'hit_path': str(hit.get('rigidBody', hit.get('collision', ''))) if hit else None})
    valid = [s for s in samples if s['valid']]
    # Use the top contact plane (e.g. a grate), not lower burner recesses.
    surface = max((s['surface_z_m'] for s in valid), default=None)
    plane = [s for s in valid if surface - s['surface_z_m'] <= .015]
    bracketed = len(plane) >= 3 and all(
        min(s['xy_m'][i] for s in plane) < center - radius*.2
        and max(s['xy_m'][i] for s in plane) > center + radius*.2
        for i, center in enumerate((cx, cy)))
    angles = sorted(math.atan2(s['xy_m'][1]-cy, s['xy_m'][0]-cx) for s in plane
                    if math.dist(s['xy_m'], [cx, cy]) > radius*.1)
    # XY extents alone accept diagonal/one-sided contacts. Require the centre
    # to lie strictly inside the contact polygon, not on a line or its edge.
    if bracketed:
        gaps = [b-a for a,b in zip(angles, angles[1:] + [angles[0] + 2*math.pi])]
        bracketed = len(angles) >= 3 and max(gaps) < math.pi - 1e-6
    return {'passed': bracketed, 'samples': samples, 'surface_z_m': surface,
            'actual_bottom_m': low[2], 'valid_sample_count': len(plane),
            'failure_reason': None if bracketed else 'no_stable_declared_support_patch',
            'method': 'local_collision_surface_rays'}


def settled_support_evidence(probe, contact, linear_velocity, angular_velocity, quaternion):
    """Require actual contact, upright orientation, a small gap and low velocity."""
    x, y, _, _ = [float(v) for v in quaternion]
    upright = 1 - 2*(x*x + y*y) >= math.cos(math.radians(10))
    speed = math.sqrt(sum(float(v)**2 for v in linear_velocity))
    angular_speed = math.sqrt(sum(float(v)**2 for v in angular_velocity))
    gap = (probe['actual_bottom_m'] - probe['surface_z_m']
           if probe['surface_z_m'] is not None else None)
    reason = probe['failure_reason']
    if reason is None:
        reason = ('invalid_kinematics' if not all(math.isfinite(v) for v in (speed, angular_speed)) else
                  'not_upright' if not upright else 'support_gap' if not -.01 <= gap <= .02 else
                  'missing_native_contact' if not contact['touching'] else
                  'moving_after_settle' if speed > .05 or angular_speed > .2 else None)
    return {**probe, 'passed': reason is None, 'failure_reason': reason,
            'contact_evidence': contact, 'upright': upright, 'gap_m': gap,
            'speed_m_s': speed, 'angular_speed_rad_s': angular_speed}
