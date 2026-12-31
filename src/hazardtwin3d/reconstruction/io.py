import json
import os
import shutil
import tempfile
from pathlib import Path

from .local_asset_paths import resolve_local_asset_paths


def copy_reference_image(image_path, output_dir):
    """Keep the original image beside scene results, without transcoding it."""
    source = Path(image_path).resolve()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f'reference{source.suffix.lower()}'
    if destination.exists() and source.samefile(destination):
        return destination
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output, prefix='.reference.', delete=False) as file:
            temporary = Path(file.name)
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return resolve_local_asset_paths(json.load(file), path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = file.name
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def load_asset_catalog(path, _ancestors=()):
    """Load a shared catalog plus optional declarative scenario additions."""
    path = Path(path).resolve()
    if path in _ancestors:
        raise ValueError('Asset catalog inheritance contains a cycle')
    catalog = load_json(path)
    if 'extends' not in catalog:
        return catalog
    reference = catalog['extends']
    if not isinstance(reference, str) or not reference:
        raise ValueError('Asset catalog extends must be a nonempty path')
    base = load_asset_catalog(path.parent / reference, (*_ancestors, path))
    if catalog.get('schema_version') != base.get('schema_version'):
        raise ValueError('Asset catalog extension must use the base schema version')
    return {'schema_version': base['schema_version'],
            'assets': [*base['assets'], *catalog['assets']]}
