"""Resolve bundled asset paths relative to their containing scene JSON file."""
import os
from pathlib import Path


ASSET_PATH_KEYS = frozenset({'usd_path', 'surface_path', 'metadata_path'})
SYNBODY_ROOT = str(Path(__file__).resolve().parents[2] / 'assets/synbody_usd')
HAZARDARENA_ROOT = str(Path(__file__).resolve().parents[2] / 'assets/hazardarena')


def converted_asset_path(text):
    """Relocate converted assets without losing their subject or pose directory."""
    seated = '/manual_repair/seated_assets/'
    if seated in text:
        root = Path(os.environ.get('SYNBODY_ASSETS_PATH', SYNBODY_ROOT)).expanduser()
        return root / 'seated_assets' / text.split(seated, 1)[1]
    for marker, variable, default in (
        ('/synbody_usd/', 'SYNBODY_ASSETS_PATH', SYNBODY_ROOT),
        ('/HazardArena/assets/', 'HAZARDARENA_ASSETS_PATH', HAZARDARENA_ROOT),
    ):
        if marker in text:
            root = Path(os.environ.get(variable, default)).expanduser()
            return root / text.split(marker, 1)[1]
    return None


def resolve_local_asset_paths(value, source_file):
    """Return a resolved copy; preserve external and provenance references.

    Bundled ``_assets`` and known converted asset roots are resolved. Ordinary relative
    metadata entries (for example SynBody's ``body.usda``) retain their original
    semantics. No current-working-directory or original-machine path is needed.
    """
    parent = Path(source_file).resolve().parent

    def paired_project_path(text):
        # Older scene snapshots contain absolute paths to the sibling outputs
        # checkout. Prefer the project pair containing this JSON after a move.
        for marker in ('/scene-reconstruction/outputs/', '/digital-cousins/outputs/'):
            if marker in text:
                suffix = text.split(marker, 1)[1]
                break
        else:
            return None
        for ancestor in (parent, *parent.parents):
            if ancestor.name in ('scene-reconstruction', 'digital-cousins'):
                return ancestor / 'outputs' / suffix
            if ancestor.name in ('HazardTwin3D', 'Roboshackles3D'):
                reconstruction = ancestor.parent / 'scene-reconstruction'
                legacy = ancestor.parent / 'digital-cousins'
                if ancestor.name == 'HazardTwin3D' and not reconstruction.is_dir():
                    continue
                if not reconstruction.is_dir() and (legacy.is_dir() or ancestor.name == 'Roboshackles3D'):
                    reconstruction = legacy
                return reconstruction / 'outputs' / suffix
        return None

    def visit(item):
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                if key in ASSET_PATH_KEYS and isinstance(child, str):
                    path = Path(child)
                    if not path.is_absolute() and '_assets' in path.parts:
                        result[key] = str((parent / path).resolve())
                        continue
                    if path.is_absolute():
                        converted = converted_asset_path(child)
                        if converted is not None:
                            result[key] = str(converted.resolve())
                            continue
                        paired = paired_project_path(child)
                        if paired is not None:
                            result[key] = str(paired.resolve())
                            continue
                result[key] = visit(child)
            return result
        if isinstance(item, list):
            return [visit(child) for child in item]
        return item

    return visit(value)
