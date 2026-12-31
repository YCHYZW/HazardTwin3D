"""Stable exceptions shared by the Python and command-line interfaces."""
class HazardTwinError(Exception):
    code = "HAZARDTWIN_ERROR"

class InputError(HazardTwinError, ValueError):
    code = "INVALID_INPUT"

class ModelError(HazardTwinError):
    code = "MODEL_ERROR"

class RuleValidationError(InputError):
    code = "INVALID_RULES"

class RuleViolationError(HazardTwinError):
    code = "RULE_VIOLATION"

class SceneValidationError(HazardTwinError):
    code = "SCENE_INVALID"

class RuntimeUnavailableError(HazardTwinError):
    code = "RUNTIME_UNAVAILABLE"

class RuntimeValidationError(HazardTwinError):
    code = "RUNTIME_VALIDATION_FAILED"

class AgentEngineError(HazardTwinError):
    code = "AGENT_ENGINE_FAILED"

class AuditRejectedError(HazardTwinError):
    code = "AUDIT_REJECTED"
