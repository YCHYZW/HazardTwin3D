from dataclasses import dataclass, asdict
from pathlib import Path

@dataclass(frozen=True)
class ReconstructionResult:
    scene_id: str
    profile: str
    output_dir: Path
    validation: dict

    @property
    def resolved_scene_path(self): return self.output_dir/'resolved_scene.json'
    @property
    def scene_spec_path(self): return self.output_dir/'scene_spec.json'
    @property
    def scene_config_path(self): return self.output_dir/'scene_config.json'
    @property
    def ok(self): return self.validation.get('status')=='passed'
    def to_dict(self):
        return {**asdict(self),'output_dir':str(self.output_dir),'resolved_scene_path':str(self.resolved_scene_path),
                'scene_spec_path':str(self.scene_spec_path),'scene_config_path':str(self.scene_config_path),'ok':self.ok}

@dataclass(frozen=True)
class TestReport:
    ok: bool
    checks: list
    simulation_executed: bool = False
    def to_dict(self): return asdict(self)
