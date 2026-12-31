"""Deterministic acceptance rules; JSON never imports or evaluates Python."""
from dataclasses import dataclass, asdict
from types import MappingProxyType
from collections.abc import Mapping
import importlib
import math
from .config import read_json
from .errors import RuleValidationError, InputError

_SELECTOR={'type':'object','properties':{'id':{'type':'string','minLength':1},'category':{'type':'string','minLength':1}},
           'minProperties':1,'additionalProperties':False}
_COMMON={'id':{'type':'string','minLength':1},'type':{'type':'string'},
         'phase':{'enum':['spec','resolved','runtime']},'severity':{'enum':['error','warning']}}
_DEFINITIONS={
 'object_count':({'selector':_SELECTOR,'min':{'type':'integer','minimum':0},'max':{'type':'integer','minimum':0}},['selector']),
 'size_range':({'selector':_SELECTOR,'axis':{'enum':['x','y','z']},'min_m':{'type':'number'},'max_m':{'type':'number'}},['selector','axis']),
 'distance':({'subject':_SELECTOR,'reference':_SELECTOR,'min_m':{'type':'number','minimum':0},'max_m':{'type':'number','minimum':0}},['subject','reference']),
 'relative_position':({'subject':_SELECTOR,'reference':_SELECTOR,'axis':{'enum':['x','y','z']},'min_delta_m':{'type':'number'},'max_delta_m':{'type':'number'}},['subject','reference','axis']),
 'field_equals':({'path':{'type':'string','minLength':1},'value':{}},['path','value']),
}
RULES_SCHEMA={'$schema':'https://json-schema.org/draft/2020-12/schema','type':'object',
 'properties':{'schema_version':{'const':'1.0'},'ruleset_id':{'type':'string'},'constraints':{'type':'array','items':{'oneOf':[
     {'type':'object','properties':{**_COMMON,**fields,'type':{'const':name}},'required':['id','type',*required], 'additionalProperties':False}
     for name,(fields,required) in _DEFINITIONS.items()]}}},'required':['schema_version','constraints'],'additionalProperties':False}

@dataclass(frozen=True)
class RuleIssue:
    rule_id: str
    phase: str
    status: str
    message: str = ''
    severity: str = 'error'
    actual: object = None
    def to_dict(self): return asdict(self)

@dataclass(frozen=True)
class RuleContext:
    request: Mapping
    spec: Mapping
    resolved: Mapping
    runtime: Mapping
    phase: str


def freeze(value):
    if isinstance(value, dict): return MappingProxyType({k:freeze(v) for k,v in value.items()})
    if isinstance(value,list): return tuple(freeze(v) for v in value)
    return value


def load_rules(value=None):
    if value is None: return {'schema_version':'1.0','constraints':[]}
    rules=read_json(value)
    from jsonschema import Draft202012Validator
    errors=list(Draft202012Validator(RULES_SCHEMA).iter_errors(rules))
    if errors: raise RuleValidationError('; '.join(e.message for e in errors[:3]))
    ids=set()
    def finite(x):
        if isinstance(x,float) and not math.isfinite(x): raise RuleValidationError('Rule values must be finite')
        if isinstance(x,dict):
            for v in x.values():finite(v)
        if isinstance(x,list):
            for v in x:finite(v)
    finite(rules)
    for rule in rules['constraints']:
        if rule['id'] in ids: raise RuleValidationError(f'Duplicate rule id: {rule["id"]}')
        ids.add(rule['id'])
        rule.setdefault('phase','resolved');rule.setdefault('severity','error')
        if rule['phase']=='runtime' and rule['type']!='field_equals':
            raise RuleValidationError('Runtime rules use field_equals on measured runtime reports')
        for low,high in [('min','max'),('min_m','max_m'),('min_delta_m','max_delta_m')]:
            if low in rule and high in rule and rule[low]>rule[high]:raise RuleValidationError(f'{rule["id"]}: lower bound exceeds upper bound')
        if rule['type']!='field_equals' and not any(k in rule for k in ('min','max','min_m','max_m','min_delta_m','max_delta_m')):
            raise RuleValidationError(f'{rule["id"]}: specify at least one bound')
        if rule['type']=='size_range' and any(rule.get(k,0)<0 for k in ('min_m','max_m')):
            raise RuleValidationError('Size bounds cannot be negative')
    return rules


def _select(data, selector):
    return [o for o in data.get('objects',[]) if all((o.get('semantic_category',o.get('category')) if k=='category' else o.get(k))==v for k,v in selector.items())]


def _field(data,path):
    for part in path.split('.'):
        if isinstance(data,(list,tuple)):data=data[int(part)]
        else:data=data[part]
    return data


def check_rule(rule,data):
    kind=rule['type']; rid=rule['id'];phase=rule['phase'];severity=rule['severity']
    actual=None
    try:
        if kind=='field_equals':
            actual=_field(data,rule['path']); passed=type(actual) is type(rule['value']) and actual==rule['value']
        elif kind=='object_count':
            actual=len(_select(data,rule['selector']))
            passed=rule.get('min',0)<=actual<=rule.get('max',math.inf)
        else:
            if kind=='size_range':
                objects=_select(data,rule['selector'])
                if not objects: return RuleIssue(rid,phase,'failed','Selector matched no objects',severity)
                actual=[o['size_m']['xyz'.index(rule['axis'])] for o in objects]
                passed=all(rule.get('min_m',-math.inf)<=v<=rule.get('max_m',math.inf) for v in actual)
            else:
                subjects=_select(data,rule['subject']);references=_select(data,rule['reference'])
                if len(subjects)!=1 or len(references)!=1:return RuleIssue(rid,phase,'failed','Subject and reference must each match exactly one object',severity)
                a,b=subjects[0]['position_m'],references[0]['position_m']
                if kind=='distance':actual=math.dist(a,b);low,high='min_m','max_m'
                else:
                    axis='xyz'.index(rule['axis']);actual=a[axis]-b[axis];low,high='min_delta_m','max_delta_m'
                passed=rule.get(low,-math.inf)<=actual<=rule.get(high,math.inf)
        return RuleIssue(rid,phase,'passed' if passed else 'failed','' if passed else 'Constraint not satisfied',severity,actual)
    except (KeyError,IndexError,TypeError,ValueError) as exc:
        return RuleIssue(rid,phase,'unverifiable',f'Required field unavailable: {exc}',severity)


def evaluate_rules(rules, *, spec, resolved, runtime=None, request=None, plugins=()):
    issues=[]
    for rule in rules['constraints']:
        data={'spec':spec,'resolved':resolved,'runtime':runtime}[rule['phase']]
        issues.append(RuleIssue(rule['id'],'runtime','not_run','Simulation not executed',rule['severity']) if data is None else check_rule(rule,data))
    for plugin in plugins:
        phase=getattr(plugin,'phase',None);rid=getattr(plugin,'rule_id',None)
        if phase not in {'spec','resolved','runtime'} or not isinstance(rid,str) or not rid or not callable(getattr(plugin,'validate',None)):
            raise RuleValidationError('Plugins require rule_id, phase and validate(context)')
        if phase=='runtime' and runtime is None:
            issues.append(RuleIssue(rid,phase,'not_run','Simulation not executed'));continue
        context=RuleContext(freeze(request or {}),freeze(spec),freeze(resolved),freeze(runtime or {}),phase)
        try:
            result=plugin.validate(context)
        except Exception as exc:
            raise RuleValidationError(f'Plugin {rid} raised {type(exc).__name__}: {exc}') from exc
        if not isinstance(result,(list,tuple)) or not result:
            raise RuleValidationError(f'Plugin {rid} must return a nonempty list of RuleIssue')
        for issue in result:
            if not isinstance(issue,RuleIssue) or issue.rule_id!=rid or issue.phase!=phase or issue.status not in {'passed','failed','unverifiable'} or issue.severity not in {'error','warning'}:
                raise RuleValidationError(f'Plugin {rid} returned an invalid issue')
        issues.extend(result)
    errors=[x for x in issues if x.severity=='error']
    status='failed' if any(x.status in {'failed','unverifiable'} for x in errors) else 'pending_runtime' if any(x.status=='not_run' for x in errors) else 'passed'
    return {'schema_version':'1.0','status':status,'issues':[x.to_dict() for x in issues]}


def load_plugin(reference):
    """Only called by an explicit CLI option, never by a JSON rules file."""
    try:
        module,name=reference.split(':',1)
        return getattr(importlib.import_module(module),name)()
    except (ValueError,AttributeError,ImportError,TypeError) as exc:
        raise InputError(f'Cannot load rule factory {reference!r}: {exc}') from exc
