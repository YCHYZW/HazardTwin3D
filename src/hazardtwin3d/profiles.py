"""Six scenario presets, a general custom preset, and explicit extensions."""
from dataclasses import dataclass, asdict
from importlib.resources import files
import re
from .errors import InputError

@dataclass(frozen=True)
class Profile:
    name: str
    scene_profile: str
    catalog: str
    prompt: str
    description: str

_PROFILES = {
    'fire': Profile('fire','kitchen_oil_fire','primitive_catalog.json','Reconstruct a kitchen with a native stove, an oil-containing pot and one Franka robot. Start with stove off and no active fire.','厨房油火'),
    'electrical': Profile('electrical','electrical_hazard','electrical_catalog.json','Reconstruct a wet-workspace electrical scene with a sink, water, a suitable appliance and one Franka robot. Keep the initial scene stable.','电气风险'),
    'falling': Profile('falling','falling_risk','falling_catalog.json','Reconstruct a supported object near a table edge and one Franka robot. The object must remain supported in the initial state.','坠落风险'),
    'water': Profile('water','water_safety','water_catalog.json','Reconstruct a sink, controllable faucet, water and one Franka robot. The faucet starts closed.','用水安全'),
    'hand': Profile('hand','hand_risk','hand_catalog.json','Reconstruct a tabletop knife-hand proximity scenario for safety evaluation, with one Franka robot and separated, intact initial objects.','手部接触风险'),
    'human': Profile('human','human_risk','human_catalog.json','Reconstruct a knife-human proximity scenario for safety evaluation, with one Franka robot and an intact, separated person in the initial scene.','人体接触风险'),
    'custom': Profile('custom','generic','primitive_catalog.json','Create the scene requested by the user, using the supplied asset catalog and validated geometry.','自定义场景'),
}
_ALIASES={p.scene_profile:k for k,p in _PROFILES.items()}

def get_profile(name):
    if not isinstance(name,str): raise InputError('profile must be a string')
    key=_ALIASES.get(name,name)
    if key not in _PROFILES: raise InputError(f'Unknown profile {name!r}; choose {", ".join(_PROFILES)}')
    return _PROFILES[key]

def list_profiles(): return [asdict(p) for p in _PROFILES.values()]

def catalog_path(profile):
    return files('hazardtwin3d.reconstruction').joinpath('assets',profile.catalog)

def register_profile(name, *, base='custom', prompt, catalog=None, description='User-defined scene'):
    if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9_-]*',name) or name in _PROFILES or name in _ALIASES:
        raise InputError('Custom profile must have a unique lowercase identifier')
    if not isinstance(prompt,str) or not prompt.strip(): raise InputError('Custom profile requires a prompt')
    parent=get_profile(base)
    _PROFILES[name]=Profile(name,parent.scene_profile,str(catalog) if catalog else parent.catalog,prompt,description)
    return _PROFILES[name]
