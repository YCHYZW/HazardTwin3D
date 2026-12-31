"""Category retrieval of rigid HazardArena conversions, loaded as USDObject."""
import math
import os
import re
from pathlib import Path

from .io import load_json


def assets_root(root=None):
    return Path(root or os.environ.get('HAZARDARENA_ASSETS_PATH',
                str(Path(__file__).resolve().parents[2] / 'assets/hazardarena'))).expanduser().resolve()


# Only exact semantic labels; never infer an appliance subtype from its siblings.
ALIASES = {'books':'book', 'bowls':'bowl', 'plates':'plate', 'cups':'cup',
           'mugs':'mug', 'spoons':'spoon', 'forks':'fork', 'knives':'knife',
           'trays':'tray', 'scissors':'scissors', 'mug':'cup'}


def labels(record):
    parts = Path(record.get('source_xml', '')).parts
    names = set()
    for value in [record.get('category', ''), *parts[2:-1]]:
        value = re.sub(r'[_-]?\d+$', '', value.lower())
        if re.fullmatch(r'[a-z][a-z0-9_]*', value):
            names.add(value)
            if value in ALIASES:
                names.add(ALIASES[value])
    # Broad directory names do not identify the shape of a specific object.
    return names - {'containers', 'tablewares', 'tools', 'electronics',
                    'kitchen_appliances', 'ingredients', 'fruit', 'drinks',
                    'snacks', 'cooked_food', 'dangerous', 'sharp', 'characters',
                    # These rigid exports are containers/products, never fluids
                    # or task effects despite directory names like drinks/water.
                    'water', 'oil', 'cooking_oil', 'liquid', 'fire', 'smoke'}


def converted_assets(queries, root=None, max_models=3):
    root = assets_root(root)
    converted = root / 'hazardarena_usd'
    manifest = converted / 'conversion_manifest.json'
    report = dict(source='HazardArena', assets_root=str(root),
                  available=manifest.is_file(), selectable=False, asset_ids=[],
                  runtime_verified=False, decision='no_conversion_manifest')
    if not manifest.is_file():
        return [], report
    try:
        data = load_json(manifest)
        if data.get('converter') != 'rigid_mjcf_to_usd_v2':
            raise ValueError('Unsupported HazardArena converter')
        records = data['assets']
        if not isinstance(records, list):
            raise ValueError('Malformed conversion manifest')
    except (OSError, ValueError, KeyError) as error:
        report.update(decision='invalid_conversion_manifest', error=str(error))
        return [], report
    found, counts = {}, {q:0 for q in queries}
    for record in sorted(records, key=lambda r:str(r.get('id', ''))):
        name = record.get('id', '')
        if record.get('status') != 'converted' or not re.fullmatch(r'ha_[a-f0-9]{20}', name):
            continue
        compatible = sorted(labels(record) & set(queries))
        wanted = [q for q in compatible if counts[q] < max_models]
        if not wanted:
            continue
        folder = (converted / name).resolve()
        if not folder.is_relative_to(converted.resolve()):
            continue
        try:
            metadata = load_json(folder / 'metadata.json')
            size = metadata['default_size_m']
            if (metadata.get('id') != name or metadata.get('source_xml') != record.get('source_xml')
                    or len(size) != 3 or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in size)
                    or metadata.get('visual_mesh_count',0)<1 or metadata.get('collision_mesh_count',0)<1
                    or metadata.get('material_format')!='OmniPBR' or not (folder/'model.usda').is_file()):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        identifier = 'hazardarena_' + name
        found[identifier] = dict(id=identifier, category=compatible[0],
            compatible_categories=sorted(labels(record)), object_type='PrimitiveObject',
            primitive_type='Cube', default_size_m=size, rgba=[1,1,1,1],
            roughness=.5, metallic=0, fixed_base=True,
            external_asset=dict(source='HazardArena', usd_path=str(folder/'model.usda'),
                metadata_path=str(folder/'metadata.json'), native_size_m=size,
                runtime_verified=False, source_xml=record['source_xml']))
        for query in wanted:
            counts[query] += 1
    report.update(selectable=bool(found), asset_ids=list(found),
                  decision='converted_rigid_usd_candidates', matched_counts=counts)
    return list(found.values()), report
