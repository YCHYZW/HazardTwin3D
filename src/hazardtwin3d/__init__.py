"""Six-category reconstruction with programmable prompts and acceptance rules."""
__version__ = '1.0.0'
from .api import reconstruct, validate_scene
from .config import EndpointConfig, ModelConfig, PromptConfig, RuntimeConfig, EngineConfig
from .profiles import list_profiles, register_profile
from .rules import RuleContext, RuleIssue
from .runtime import doctor, render
from .evaluation import score_episode, check_dataset, evaluate
from .testing import quick_test, run_tests
from .jobs import run_config, load_config
from .results import ReconstructionResult, TestReport
from .errors import HazardTwinError

__all__ = ['run_config','load_config','reconstruct','validate_scene','EndpointConfig','ModelConfig','PromptConfig','RuntimeConfig','EngineConfig',
           'list_profiles','register_profile','RuleContext','RuleIssue','doctor','render','score_episode',
           'check_dataset','evaluate','quick_test','run_tests','ReconstructionResult','TestReport','HazardTwinError']
