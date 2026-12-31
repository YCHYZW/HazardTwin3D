"""Shared static SynBody assets for hand and human profiles.

Conversion happens offline. The simulator loads cached USDs with one rigid link
and many regional colliders; no SMPL-X or Blender dependency is imported here.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path

VERSION = 'synbody_static_v2'
DEFAULT_ROOT = str(Path(__file__).resolve().parents[2] / 'assets/synbody_usd')


def _within(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('SynBody metadata path escapes its subject directory')
    if not path.is_file() or not path.stat().st_size:
        raise ValueError('Missing SynBody file: ' + str(path))
    return str(path)


def converted_assets(root=None, max_subjects=3, selected_subject=None):
    root = Path(root or os.environ.get('SYNBODY_ASSETS_PATH', DEFAULT_ROOT)).expanduser()
    report = dict(source='SynBody', assets_root=str(root), available=root.is_dir(),
                  selectable=False, decision='conversion_manifest_not_found', asset_ids=[], errors=[])
    manifest = root / 'manifest.json'
    if not manifest.is_file():
        return [], report
    try:
        value = json.loads(manifest.read_text())
        if value.get('version') != VERSION:
            raise ValueError('Unsupported SynBody converter version')
        subjects = value['subjects']
        if not isinstance(subjects, list):
            raise ValueError('subjects must be a list')
    except (OSError, ValueError, KeyError) as error:
        report['decision'] = 'invalid_conversion_manifest'
        report['errors'].append(str(error))
        return [], report
    assets = []
    accepted = 0
    if selected_subject is not None:
        # Existing scenes bind one subject; avoid opening every subject's mesh,
        # texture and metadata files merely to filter them out afterwards.
        subjects = [s for s in subjects if isinstance(s,dict) and s.get('subject')==selected_subject]
    for subject in sorted(subjects, key=lambda s: str(s.get('subject', '')) if isinstance(s, dict) else ''):
        if max_subjects is not None and accepted >= max_subjects: break
        try:
            name = subject['subject']
            if not isinstance(name, str) or not name.isdigit():
                raise ValueError('Invalid subject id')
            folder = root / name
            metadata = json.loads(Path(_within(folder, 'metadata.json')).read_text())
            if metadata.get('version') != VERSION or metadata.get('unit') != 'm' or metadata.get('up_axis') != 'Z':
                raise ValueError('Unsupported version/units/axis')
            records = []
            for texture in metadata['texture_files']: _within(folder, texture)
            for variant in metadata['variants']:
                kind = variant['kind']
                if kind not in {'body', 'left_hand', 'right_hand'}:
                    raise ValueError('Unknown human variant')
                size = variant['size_m']
                if len(size) != 3 or any(type(v) not in (float,int) or not math.isfinite(v) or v<=0 for v in size):
                    raise ValueError('Invalid human dimensions')
                if len(variant['collider_regions']) < (10 if kind=='body' else 5):
                    raise ValueError('Insufficient human collision regions')
                binding = dict(source='SynBody', subject=name, kind=kind,
                    usd_path=_within(folder, variant['usd_path']),
                    surface_path=_within(folder, variant['surface_path']),
                    metadata_path=str((folder/'metadata.json').resolve()), native_size_m=size,
                    pose=variant['pose'], regions=variant['regions'],
                    material_names=variant['material_names'], material_skin=variant['material_skin'],
                    landmarks=variant['landmarks'], runtime_verified=metadata.get('runtime_verified',False))
                records.append(dict(id=f'synbody_{name}_{kind}', category='person' if kind=='body' else 'human_hand',
                    compatible_categories=['person'] if kind=='body' else ['human_hand','hand'],
                    object_type='PrimitiveObject', primitive_type='Cube', default_size_m=size,
                    rgba=[1,1,1,1], roughness=.65, metallic=0, fixed_base=True, visual_only=False,
                    hand_geometry='human_body_v1' if kind=='body' else 'palm_fingers_v1',
                    human_asset=binding, description='Textured static SynBody mesh with regional colliders; preserve material and proportions'))
            if {r['human_asset']['kind'] for r in records} != {'body','left_hand','right_hand'}:
                raise ValueError('Incomplete body/left/right subject conversion')
            assets.extend(records); accepted += 1
        except (OSError, ValueError, KeyError, TypeError) as error:
            report['errors'].append(str(error))
    report.update(selectable=bool(assets), asset_ids=[a['id'] for a in assets],
                  decision='converted_static_assets_available' if assets else 'no_complete_converted_subjects',
                  runtime_verified=False)
    return assets, report


def attach_to_catalog(catalog, assets):
    """Upgrade trusted fallbacks as well as exposing explicit left/right variants."""
    if not assets: return
    first = {a['human_asset']['kind']: a for a in assets
             if a['human_asset']['subject']==assets[0]['human_asset']['subject']}
    for asset in catalog['assets']:
        geometry = asset.get('hand_geometry')
        kind = asset.get('human_asset', {}).get('kind') or (
            'body' if geometry=='human_body_v1' or asset.get('category') in
            {'person','human','human_body','man','woman'} else
            'left_hand' if asset.get('category')=='left_hand' else
            'right_hand' if geometry=='palm_fingers_v1' or asset.get('category') in
            {'hand','human_hand','right_hand'} else None)
        if kind:
            replacement = deepcopy(first[kind])
            replacement.update(id=asset['id'], category=asset['category'],
                               compatible_categories=asset.get('compatible_categories',[asset['category']]))
            asset.update(replacement)
    existing = {a['id'] for a in catalog['assets']}
    catalog['assets'].extend(deepcopy(a) for a in assets if a['id'] not in existing)


def select_subject(output_dir, profile, resume=True, state_dir=None):
    """Reserve one subject per scene; retries reuse it and profiles rotate separately."""
    import fcntl
    from .io import write_json
    assets, report = converted_assets(max_subjects=None)
    subjects = sorted({a['human_asset']['subject'] for a in assets}, key=int)
    output = Path(output_dir)
    selection_path = output / 'synbody_selection.json'
    state = Path(state_dir or os.environ.get('SYNBODY_SELECTION_STATE_DIR',
        str(Path(__file__).resolve().parents[2] / 'outputs' / 'asset_selection')))
    state.mkdir(parents=True, exist_ok=True)
    with (state / 'synbody.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if resume and selection_path.is_file():
            saved = json.loads(selection_path.read_text())
            if saved.get('profile') == profile:
                selected = saved['subject']
                if selected not in subjects or saved.get('assets_root') != report['assets_root']:
                    raise ValueError('Pinned SynBody subject is unavailable; restore assets or use --fresh')
                return selected
        if not subjects:
            return None  # Keep the existing procedural fallback if nothing was converted.
        cursor_path = state / (profile + '.json')
        last = json.loads(cursor_path.read_text()).get('last_subject') if cursor_path.is_file() else None
        selected = next((s for s in subjects if last is None or int(s) > int(last)), subjects[0])
        output.mkdir(parents=True, exist_ok=True)
        write_json(selection_path, dict(profile=profile, subject=selected,
            assets_root=report['assets_root'], policy='ascending_subject_id_wrap'))
        write_json(cursor_path, dict(last_subject=selected))
        return selected


def scene_catalog(catalog, output_dir, profile, resume=True, selected_subject=None, selected_cookware=None):
    """Apply the reserved subject through the common retrieval path."""
    from .asset_retrieval import retrieve_assets
    subject = selected_subject or select_subject(output_dir, profile, resume=resume)
    result, report = retrieve_assets(catalog, profile=profile, synbody_subject=subject)
    from .cookware_selection import select_cookware, attach_selection
    cookware = selected_cookware or select_cookware(output_dir, profile, resume=resume)
    result = attach_selection(result, cookware)
    if cookware:
        report['cookware_selection'] = dict(asset_id=cookware['id'],
            index=cookware['cookware_sequence_index'], policy='ordered_open_cookware_wrap')
    return result, report, subject


def proportional_size(requested, asset):
    binding = asset.get('human_asset')
    if not binding: return requested
    native = binding['native_size_m']
    axis = 2 if binding['kind']=='body' else 1
    factor = requested[axis] / native[axis]
    return [float(v)*factor for v in native]


def prepare_static_human(config, logical):
    binding = logical.get('human_asset')
    if not binding: return False
    for key in ('usd_path','surface_path','metadata_path'):
        if not Path(binding[key]).is_file():
            raise ValueError('Converted SynBody asset is missing: ' + binding[key])
    native = binding['native_size_m']
    factors = [logical['size_m'][i]/native[i] for i in range(3)]
    if max(factors)-min(factors) > 1e-5:
        raise ValueError('SynBody human assets require uniform scaling')
    config.clear()
    config.update(type='USDObject', name=logical['id'], usd_path=binding['usd_path'],
        category=logical.get('semantic_category') or logical.get('category') or
                 ('person' if binding['kind']=='body' else 'human_hand'), position=list(logical['position_m']),
        orientation=list(logical['orientation_xyzw']), scale=[factors[0]] * 3,
        fixed_base=True, visual_only=False, include_default_states=True)
    return True


class SurfaceProjector:
    """Closest visible triangle mapping, used only when a contact first occurs."""
    def __init__(self, binding, size_m):
        import numpy as np
        self.np = np
        native = binding['native_size_m']
        self.scale = size_m[2 if binding['kind']=='body' else 1] / native[2 if binding['kind']=='body' else 1]
        with np.load(binding['surface_path'], allow_pickle=False) as data:
            self.points = data['points'].astype(float) * self.scale
            self.faces = data['triangles']
            self.regions = data['regions']
            self.materials = data['materials']
        self.binding = binding
        self.max_distance = .05 if binding['kind']=='body' else .025

    def project(self, point, outward):
        np = self.np
        p = np.asarray(point, dtype=float)
        best = None
        # Exact nearest point on each triangle: its plane projection when inside,
        # otherwise the nearest point on its three edges. Bounded memory chunks.
        for start in range(0,len(self.faces),8192):
            triangles = self.points[self.faces[start:start+8192]]
            a,b,c = (triangles[:,i] for i in range(3))
            ab,ac = b-a,c-a
            n = np.cross(ab,ac)
            length2 = np.sum(n*n,axis=1)
            projected = p - n * (np.sum((p-a)*n,axis=1)/np.maximum(length2,1e-20))[:,None]
            v = projected-a
            d00,d01,d11 = np.sum(ab*ab,axis=1),np.sum(ab*ac,axis=1),np.sum(ac*ac,axis=1)
            d20,d21 = np.sum(v*ab,axis=1),np.sum(v*ac,axis=1)
            denom = np.maximum(d00*d11-d01*d01,1e-20)
            u,w = (d11*d20-d01*d21)/denom,(d00*d21-d01*d20)/denom
            inside = (u>=0)&(w>=0)&(u+w<=1)&(length2>1e-18)
            closest = np.zeros_like(projected)
            distances = np.full(len(a),np.inf)
            for left,right in ((a,b),(b,c),(c,a)):
                edge = right-left
                t = np.clip(np.sum((p-left)*edge,axis=1)/np.maximum(np.sum(edge*edge,axis=1),1e-20),0,1)
                candidate = left+t[:,None]*edge
                dist = np.sum((p-candidate)**2,axis=1)
                mask = dist<distances
                closest[mask],distances[mask] = candidate[mask],dist[mask]
            closest[inside] = projected[inside]
            distances[inside] = np.sum((projected[inside]-p)**2,axis=1)
            distances[length2<=1e-18] = np.inf
            index = int(np.argmin(distances))
            if not math.isfinite(float(distances[index])): continue
            if best is None or distances[index]<best[0]:
                normal = n[index]/math.sqrt(length2[index])
                if float(np.dot(normal,outward))<0: normal=-normal
                best = (float(distances[index]),closest[index],normal,start+index)
        if best is None or best[0] > self.max_distance**2:
            return None  # A proxy contact far from visible tissue/cloth is not evidence.
        index = best[3]
        material = int(self.materials[index])
        return dict(point=best[1].tolist(), normal=best[2].tolist(),
                    region=self.binding['regions'][int(self.regions[index])],
                    surface='skin' if self.binding['material_skin'][material] else 'clothing',
                    material=self.binding['material_names'][material], distance_m=math.sqrt(best[0]))
