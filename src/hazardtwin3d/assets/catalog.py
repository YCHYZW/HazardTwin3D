"""Bind user-owned USD/mesh assets to the scene compiler's catalog."""
import copy
from ..integrations.preparation import file_digest
import json
import math
from pathlib import Path
import re
from ..errors import InputError

SUPPORTED_FORMATS = {'.usd', '.usda', '.usdc', '.obj', '.stl', '.ply', '.glb', '.gltf'}


def validate_assets(config, base_dir=None):
    if not isinstance(config, dict) or set(config) - {'root', 'include_builtin', 'discover', 'entries'}:
        raise InputError('assets accepts root, include_builtin, discover and entries')
    result = copy.deepcopy(config)
    base = Path(base_dir or Path.cwd()).expanduser().resolve()
    root = result.get('root', '.')
    if not isinstance(root, str): raise InputError('assets.root must be a path string')
    root = (base / Path(root).expanduser()).resolve()
    result['root'] = str(root)
    for flag in ('include_builtin', 'discover'):
        if flag in result and type(result[flag]) is not bool: raise InputError(f'assets.{flag} must be boolean')
    entries = result.get('entries', [])
    if not isinstance(entries, list): raise InputError('assets.entries must be an array')
    seen = set()
    for item in entries:
        if not isinstance(item, dict) or set(item) - {'id','path','category','native_size_m','size_m','fixed_base','visual_only','rgba','meters_per_unit'}:
            raise InputError('Unknown custom asset field')
        identifier = item.get('id')
        if not isinstance(identifier,str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',identifier) or identifier in seen:
            raise InputError('Custom assets need unique letter-led IDs')
        seen.add(identifier)
        if not isinstance(item.get('path'),str): raise InputError(f'Asset {identifier} needs path')
        path = (root / Path(item['path']).expanduser()).resolve()
        if path.suffix.lower() not in SUPPORTED_FORMATS: raise InputError(f'Unsupported asset format: {path.suffix}')
        if not path.is_file(): raise InputError(f'Asset file does not exist: {path}')
        item['path'] = str(path)
        if not isinstance(item.get('category'),str) or not item['category'].strip(): raise InputError('Asset category is required')
        if path.suffix.lower() in {'.usd','.usda','.usdc'} and 'native_size_m' not in item:
            raise InputError('USD assets require native_size_m (authored bounding dimensions in meters)')
        for field in ('native_size_m','size_m','rgba'):
            if field not in item: continue
            size = item[field]; length = 4 if field == 'rgba' else 3
            if not isinstance(size,list) or len(size)!=length or any(type(v) not in (int,float) or not math.isfinite(v) or (not 0<=v<=1 if field=='rgba' else v<=0) for v in size):
                raise InputError(f'Invalid asset {field}')
        for flag in ('fixed_base','visual_only'):
            if flag in item and type(item[flag]) is not bool: raise InputError(f'{flag} must be boolean')
        unit = item.get('meters_per_unit',1)
        if type(unit) not in (int,float) or not math.isfinite(unit) or unit<=0: raise InputError('meters_per_unit must be positive')
        if path.suffix.lower() in {'.usd','.usda','.usdc'} and unit != 1:
            raise InputError('USD must already use meters and Z-up; meters_per_unit applies to mesh conversion only')
    return result


def prepare_catalog(catalog, config, output_dir):
    """Return a catalog with explicit custom assets; never overwrite builtin IDs."""
    config = validate_assets(config)
    result = copy.deepcopy(catalog) if config.get('include_builtin',True) else {'schema_version':'1.1','assets':[]}
    # Custom configurations are deterministic unless discovery is explicitly requested.
    result['discover_external_assets'] = config.get('discover',False)
    ids = {a['id'] for a in result['assets']}
    for entry in config.get('entries',[]):
        if entry['id'] in ids: raise InputError(f'Asset ID conflicts with catalog: {entry["id"]}; use a unique ID')
        source = Path(entry['path']); directory = Path(output_dir)/'assets'/entry['id']
        directory.mkdir(parents=True,exist_ok=True)
        if source.suffix.lower() in {'.usd','.usda','.usdc'}:
            usd = source; native_size = entry['native_size_m']
            conversion = 'authored_usd; requires meter units, Z-up and centered origin'
        else:
            from .mesh_cache import convert_cached
            usd = directory/'model.usda'
            native_size = convert_cached(source,usd,meters_per_unit=entry.get('meters_per_unit',1))
            conversion = 'geometry_only; centered, Z-up input, convex-hull collisions; textures/rigs not imported'
        metadata = directory/'metadata.json'
        metadata.write_text(json.dumps({'source':str(source),'source_sha256':file_digest(source),
            'native_size_m':native_size,'conversion':conversion},indent=2)+'\n')
        result['assets'].append({'id':entry['id'],'category':entry['category'],'compatible_categories':[entry['category']],
            'object_type':'PrimitiveObject','primitive_type':'Cube', # bounding proxy only; compiler emits USDObject
            'default_size_m':entry.get('size_m',native_size),'rgba':entry.get('rgba',[.65,.65,.65,1]),
            'fixed_base':entry.get('fixed_base',True),'visual_only':entry.get('visual_only',False),
            'external_asset':{'source':'LocalMesh','usd_path':str(usd.resolve()),'metadata_path':str(metadata.resolve()),'native_size_m':native_size}})
        ids.add(entry['id'])
    return result
