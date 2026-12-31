"""Prefer migrated project assets while respecting explicit user paths."""
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHARED_BEHAVIOR_DATA_PATH = PROJECT_ROOT / 'assets/behavior'


def configure_project_paths(project_root=PROJECT_ROOT):
    root = Path(project_root)
    for data in (root / 'assets/behavior', SHARED_BEHAVIOR_DATA_PATH,
                 root.parent / 'behavior_runtime/datasets'):
        if (data / 'omnigibson-robot-assets').is_dir() and (data / 'omnigibson.key').is_file():
            os.environ.setdefault('OMNIGIBSON_DATA_PATH', str(data))
            break
    os.environ.setdefault('SYNBODY_ASSETS_PATH',
                          str(root / 'assets/synbody_usd'))
    hazard = root / 'assets/hazardarena'
    if (hazard / 'obj').is_dir():
        os.environ.setdefault('HAZARDARENA_ASSETS_PATH', str(hazard))
    os.environ.setdefault('OMNIGIBSON_APPDATA_PATH', str(Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'hazardtwin3d/omnigibson_appdata'))
