"""Configuration contains credential environment-variable names, never keys."""
from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit
from .errors import InputError


def read_json(value):
    if isinstance(value, dict):
        import copy
        return copy.deepcopy(value)
    try:
        return json.loads(Path(value).expanduser().read_text(encoding='utf-8'))
    except (OSError, TypeError, ValueError) as exc:
        raise InputError(f'Cannot read JSON configuration: {exc}') from exc

@dataclass(frozen=True)
class EndpointConfig:
    model: str
    base_url: str = 'https://api.openai.com/v1'
    api_key_env: str | None = 'OPENAI_API_KEY'
    timeout_s: float = 120
    max_retries: int = 2
    json_mode: bool = True
    reasoning_effort: str | None = None

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise InputError('A nonempty model name is required')
        url = urlsplit(self.base_url)
        if url.scheme not in {'http','https'} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise InputError('base_url must be an HTTP(S) endpoint without credentials, query or fragment')
        if self.api_key_env is not None and (not isinstance(self.api_key_env, str) or not self.api_key_env.isidentifier()):
            raise InputError('api_key_env must name an environment variable or be null for unauthenticated services')
        if type(self.json_mode) is not bool: raise InputError('json_mode must be boolean')
        if type(self.timeout_s) not in (int,float) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise InputError('timeout_s must be positive and finite')
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 10:
            raise InputError('max_retries must be an integer from 0 to 10')

    def client(self):
        from .reconstruction.model_client import OpenAICompatibleClient
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if self.api_key_env and not key:
            raise InputError(f'Set {self.api_key_env} for model access')
        if not self.json_mode:
            raise InputError('The preserved agent engine requires JSON response_format; json_mode=false is unsupported')
        return OpenAICompatibleClient(self.base_url, key, self.model, timeout_s=self.timeout_s, max_retries=self.max_retries + 1, reasoning_effort=self.reasoning_effort)

@dataclass(frozen=True)
class ModelConfig:
    generator: EndpointConfig
    auditor: EndpointConfig | None = None

    def __post_init__(self):
        if not isinstance(self.generator,EndpointConfig) or (self.auditor is not None and not isinstance(self.auditor,EndpointConfig)):
            raise InputError('ModelConfig requires generator and optionally auditor endpoints')

    @classmethod
    def from_env(cls):
        model = os.environ.get('HAZARDTWIN_MODEL') or os.environ.get('MODEL_NAME')
        if not model: raise InputError('Provide generator/auditor models or set HAZARDTWIN_MODEL')
        endpoint=EndpointConfig(model,os.environ.get('MODEL_BASE_URL',os.environ.get('OPENAI_BASE_URL','https://api.openai.com/v1')),
                                os.environ.get('MODEL_API_KEY_ENV','OPENAI_API_KEY'))
        return cls(endpoint,endpoint)

    @classmethod
    def from_file(cls,path):
        value=read_json(path)
        if not isinstance(value,dict) or set(value)-{'generator','auditor'} or 'generator' not in value:
            raise InputError('models requires generator and optionally auditor; planner/vision are not the original two-agent roles')
        try: return cls(EndpointConfig(**value['generator']),EndpointConfig(**value['auditor']) if value.get('auditor') else None)
        except TypeError as exc: raise InputError(f'Invalid model configuration: {exc}') from exc

    def to_dict(self): return {'generator':asdict(self.generator),'auditor':asdict(self.auditor or self.generator)}

@dataclass(frozen=True)
class EngineConfig:
    """Parameters of the original MultiSceneAgents entry point; defaults unchanged."""
    max_revisions: int = 5
    generation_attempts: int = 5
    max_model_calls: int = 48
    max_seconds: float = 2400
    object_budget: int = 48
    custom_asset_budget: int = 16
    resume: bool = True
    reaudit_existing: bool = False

    def __post_init__(self):
        for name,low,high in [('max_revisions',0,5),('generation_attempts',1,10),('object_budget',1,128),('custom_asset_budget',1,32)]:
            value=getattr(self,name)
            if type(value) is not int or not low<=value<=high: raise InputError(f'engine.{name} must be {low}..{high}')
        if type(self.max_model_calls) is not int or self.max_model_calls<1: raise InputError('engine.max_model_calls must be positive')
        if type(self.max_seconds) not in (float,int) or not math.isfinite(self.max_seconds) or self.max_seconds<=0: raise InputError('engine.max_seconds must be positive and finite')
        if type(self.resume) is not bool: raise InputError('engine.resume must be boolean')
        if type(self.reaudit_existing) is not bool: raise InputError('engine.reaudit_existing must be boolean')
        if self.reaudit_existing and not self.resume: raise InputError('reaudit_existing requires engine.resume=true')

    @classmethod
    def from_value(cls,value):
        if isinstance(value,cls): return value
        try: return cls(**(value or {}))
        except TypeError as exc: raise InputError(f'Invalid engine configuration: {exc}') from exc

@dataclass(frozen=True)
class PromptConfig:
    """Role-specific additions to original prompts, applied on every model call.

    generator and auditor are independent; neither replaces engine contracts.
    vision/planner/repair are legacy generator-only aliases.
    """
    generator: str = ''
    auditor: str = ''
    vision: str = ''
    planner: str = ''
    repair: str = ''

    def __post_init__(self):
        if any(not isinstance(v,str) for v in asdict(self).values()):
            raise InputError('Prompt extensions must be strings')

    @classmethod
    def from_file(cls,path):
        try: return cls(**read_json(path))
        except TypeError as exc: raise InputError(f'Invalid prompts: {exc}') from exc

@dataclass(frozen=True)
class RuntimeConfig:
    python: str | None = None
    timeout_s: float = 600
    behavior_assets: str | None = None
    synbody_assets: str | None = None
    hazardarena_assets: str | None = None
    full_mesh: bool = False

    def __post_init__(self):
        if type(self.timeout_s) not in (int,float) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise InputError('Runtime timeout_s must be positive and finite')
        if type(self.full_mesh) is not bool: raise InputError('full_mesh must be boolean')

    @classmethod
    def from_file(cls, path):
        value=read_json(path);base=Path(path).resolve().parent
        if not isinstance(value,dict): raise InputError('Runtime configuration must be an object')
        for key in ('behavior_assets','synbody_assets','hazardarena_assets'):
            if value.get(key): value[key]=str((base/Path(value[key]).expanduser()).resolve())
        if value.get('python') and ('/' in value['python'] or '\\' in value['python']):
            value['python']=str((base/Path(value['python']).expanduser()).resolve())
        try: return cls(**value)
        except TypeError as exc: raise InputError(f'Invalid runtime configuration: {exc}') from exc
