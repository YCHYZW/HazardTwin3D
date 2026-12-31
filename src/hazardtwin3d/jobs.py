"""One versioned JSON contract for single-scene runs and batch acceptance tests."""
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
import shutil
from uuid import uuid4
from contextlib import contextmanager, redirect_stdout
import sys
from dataclasses import asdict, is_dataclass
from importlib.resources import files
import json
from pathlib import Path
import jsonschema
from .api import reconstruct, write_json
from .integrations.preparation import file_digest as _file_digest, FileDigests
from .integrations.parallel import completed_jobs
from .assets.catalog import validate_assets
from .config import read_json, ModelConfig, PromptConfig, RuntimeConfig, EngineConfig
from .errors import InputError, HazardTwinError
from .profiles import get_profile
from .results import TestReport
from .rules import load_rules

CONFIG_SCHEMA = json.loads(files('hazardtwin3d').joinpath('resources/config.schema.json').read_text())


def _path(value, base):
    return str((base / Path(value).expanduser()).resolve())


def normalize_request(value, base):
    """Resolve paths at the configuration boundary, before model calls or output creation."""
    result = copy.deepcopy(value)
    for field in ('image','scene_spec','models','rules','prompts','runtime','asset_catalog'):
        if isinstance(result.get(field),str): result[field] = _path(result[field],base)
    if 'assets' in result: result['assets'] = validate_assets(result['assets'],base)
    if 'max_attempts' in result and 'scene_spec' not in result:
        if 'engine' in result: raise InputError('Use engine.generation_attempts instead of combining engine and max_attempts')
        result['engine']={'generation_attempts':result.pop('max_attempts')}
    if 'engine' in result: result['engine']=EngineConfig.from_value(result['engine'])
    if 'models' in result: result['models'] = ModelConfig.from_file(result['models'])
    if 'prompts' in result: result['prompts'] = PromptConfig.from_file(result['prompts'])
    if 'runtime' in result:
        runtime = result['runtime']
        if isinstance(runtime,str): result['runtime'] = RuntimeConfig.from_file(runtime)
        else:
            for field in ('behavior_assets','synbody_assets','hazardarena_assets'):
                if runtime.get(field): runtime[field] = _path(runtime[field],base)
            if runtime.get('python') and ('/' in runtime['python'] or '\\' in runtime['python']):
                runtime['python'] = _path(runtime['python'],base)
            result['runtime'] = RuntimeConfig(**runtime)
    result['rules'] = load_rules(result.get('rules'))
    get_profile(result.get('profile','custom'))
    has_spec = 'scene_spec' in result
    has_generation = any(result.get(k) for k in ('image','text','prompt'))
    if has_spec == has_generation: raise InputError('Each scene needs scene_spec OR image with optional text/prompt')
    if not has_spec and not result.get('image'):raise InputError('Original dual-agent reconstruction requires an image; text/prompt supplement the reference')
    if not has_spec and result.get('render') is False:raise InputError('Original dual-agent reconstruction cannot disable rendering')
    if has_spec:
        result['scene_spec'] = read_json(result['scene_spec'])
        if not isinstance(result['scene_spec'],dict): raise InputError('scene_spec must be an object')
    return result


def load_config(config, *, base_dir=None, scene_ids=None):
    """Validate a file/dict; nested fields replace defaults as a whole (no implicit deep merge)."""
    document = read_json(config)
    errors = sorted(jsonschema.Draft202012Validator(CONFIG_SCHEMA).iter_errors(document),key=lambda e:str(list(e.path)))
    if errors:
        error = errors[0]; path = '.'.join(str(x) for x in error.path) or '$'
        raise InputError(f'Config {path}: {error.message}')
    base = Path(base_dir or (Path(config).expanduser().resolve().parent if not isinstance(config,dict) else Path.cwd())).resolve()
    ids = [scene['id'] for scene in document['scenes']]
    if len(ids)!=len(set(ids)): raise InputError('Duplicate scene id')
    if scene_ids is not None and (not scene_ids or set(scene_ids)-set(ids)):
        raise InputError('Selected scene IDs are empty or unknown')
    cases=[]
    for scene in document['scenes']:
        if scene_ids is not None and scene['id'] not in scene_ids: continue
        request = {**document.get('defaults',{}),**scene['input']}
        # Case id is an output identifier; an authored spec retains its own scene_id.
        if 'scene_spec' not in request: request.setdefault('scene_id',scene['id'])
        cases.append({'id':scene['id'],'input':normalize_request(request,base),
                      'expect':scene.get('expect',{'status':'passed'})})
    return document,cases


def _serialize(value):
    if is_dataclass(value): return asdict(value)
    if isinstance(value,dict): return {k:_serialize(v) for k,v in value.items()}
    if isinstance(value,list): return [_serialize(v) for v in value]
    return value


def _case_fingerprint(case, digest_file=_file_digest):
    request=_serialize(case)
    engine=asdict(EngineConfig.from_value(request['input'].get('engine')))
    request['input']['engine']=engine
    for key in ('resume','reaudit_existing'): engine.pop(key,None)
    dependencies={}
    values=case['input']
    for key in ('image','asset_catalog'):
        value=values.get(key)
        if isinstance(value,str) and Path(value).is_file(): dependencies[value]=digest_file(value)
    for entry in values.get('assets',{}).get('entries',[]):
        path=entry.get('path')
        if path and Path(path).is_file(): dependencies[path]=digest_file(path)
    profile=asdict(get_profile(values.get('profile','custom')))
    from .api import load_catalog
    catalog=load_catalog(get_profile(profile['name']),values.get('asset_catalog'))
    payload={'case':request,'dependencies':dependencies,'profile':profile,'catalog':catalog}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def _artifact_digests(directory):
    # Include the final evidence used for acceptance, rather than only trusting a report.
    names=['scene_spec.json','resolved_scene.json','validation.json','package.validation.json',
           'audit_report.json','rules.report.json','checkpoint.json','case.report.json',
           'render/scene.png','render/runtime_validation.json','render/source.sha256']
    return {name:_file_digest(directory/name) for name in names if (directory/name).is_file()}


def _completed_case(directory,fingerprint):
    state_path=directory/'case.state.json'
    if not state_path.is_file(): return None
    state=read_json(state_path)
    if state.get('fingerprint')!=fingerprint or not state.get('complete'): return None
    digests=state.get('artifacts',{})
    if not digests or any(not (directory/name).is_file() or _file_digest(directory/name)!=value for name,value in digests.items()): return None
    check=read_json(directory/'case.report.json')
    return check if check['status']=='passed' else None


def _run_case(case,output,fingerprint,profiles):
    # Spawned processes do not inherit user registrations or mutable environment state.
    from .profiles import _PROFILES, Profile
    _PROFILES.update({value['name']:Profile(**value) for value in profiles})
    directory=Path(output)/'scenes'/case['id']
    request=copy.deepcopy(case['input'])
    # Offline compilation has no checkpoint; preserve partial evidence before retry.
    if directory.exists() and any(directory.iterdir()) and ('scene_spec' in request or not (directory/'request.json').is_file()):
        archive=Path(output)/'attempts'/case['id']/uuid4().hex
        archive.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(directory),str(archive))
    try:
        with redirect_stdout(sys.stderr):
            result=reconstruct(**request,output_dir=directory)
        actual=result.validation
    except HazardTwinError as exc:
        actual={'error_code':exc.code,'error':str(exc)}
    except Exception as exc:
        actual={'error_code':'UNEXPECTED_ERROR','error':str(exc),'error_type':type(exc).__name__}
    passed=all(actual.get(k)==v for k,v in case['expect'].items())
    check={'name':case['id'],'status':'passed' if passed else 'failed','actual':actual,
           'expected':case['expect'],'output_dir':str(directory)}
    write_json(directory/'case.report.json',check)
    write_json(directory/'case.state.json',{'fingerprint':fingerprint,'complete':True,'artifacts':_artifact_digests(directory)})
    return check


@contextmanager
def _batch_lock(output):
    import fcntl
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/('.'+output.name+'.batch.lock')).open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc: raise InputError('Another batch owns this output directory') from exc
        try: yield
        finally: fcntl.flock(lock,fcntl.LOCK_UN)


def run_config(config, *, output_dir, base_dir=None, scene_ids=None, workers=None, resume=None, reaudit_existing=None):
    """Run independent scenes in isolated processes; resume matching inputs safely.

    Keyword controls override JSON execution options. GPU admission still uses the
    original engine's GPU_RENDER_CONCURRENCY (default 1).
    """
    document,cases=load_config(config,base_dir=base_dir,scene_ids=scene_ids)
    execution=document.get('execution',{})
    workers=execution.get('workers',1) if workers is None else workers
    resume=execution.get('resume',False) if resume is None else resume
    review_override=reaudit_existing is not None or 'reaudit_existing' in execution
    reaudit_existing=execution.get('reaudit_existing',False) if reaudit_existing is None else reaudit_existing
    if type(workers) is not int or not 1<=workers<=32: raise InputError('workers must be 1..32')
    if type(resume) is not bool or type(reaudit_existing) is not bool: raise InputError('resume and reaudit_existing must be boolean')
    if reaudit_existing and not resume: raise InputError('Batch reaudit_existing requires resume=true')
    for case in cases:
        if 'scene_spec' not in case['input']:
            options=asdict(case['input'].get('engine',EngineConfig()))
            if resume: options['resume']=True
            if review_override: options['reaudit_existing']=reaudit_existing
            case['input']['engine']=EngineConfig(**options)
    digests=FileDigests()
    fingerprints={case['id']:_case_fingerprint(case,digests) for case in cases}
    from .profiles import list_profiles
    profiles=list_profiles()
    output=Path(output_dir).expanduser().resolve()
    with _batch_lock(output):
        if output.exists() and not output.is_dir(): raise InputError('Batch output must be a directory')
        state_path=output/'batch.state.json'
        if output.exists() and any(output.iterdir()):
            if not resume or not state_path.is_file(): raise InputError('Config output must be empty or a resumable batch with resume=true')
            state=read_json(state_path)
            saved=state.get('fingerprints',{})
            for case_id,digest in fingerprints.items():
                if case_id in saved and saved[case_id]!=digest:
                    raise InputError(f'Batch input changed for {case_id}; use a new output directory')
        else: saved={}
        write_json(state_path,{'fingerprints':{**saved,**fingerprints}})
        write_json(output/'config.json',document)
        write_json(output/'config.resolved.json',_serialize(cases))
        completed={};pending=[]
        for case in cases:
            check=_completed_case(output/'scenes'/case['id'],fingerprints[case['id']]) if resume else None
            review=case['input'].get('engine',EngineConfig()).reaudit_existing if 'scene_spec' not in case['input'] else False
            if check and not review: completed[case['id']]={**check,'skipped':True}
            else: pending.append(case)
        def persist():
            checks=[completed[case['id']] for case in cases if case['id'] in completed]
            write_json(output/'report.json',{'ok':False,'complete':False,'checks':checks})
        persist()
        if workers==1:
            for case in pending:
                completed[case['id']]=_run_case(case,output,fingerprints[case['id']],profiles)
                persist()
        elif pending:
            with ProcessPoolExecutor(max_workers=min(workers,len(pending)),mp_context=multiprocessing.get_context('spawn')) as pool:
                def submit(pool,case):
                    return pool.submit(_run_case,case,output,fingerprints[case['id']],profiles)
                for case,result in completed_jobs(pool,pending,submit,window=2*workers):
                    completed[case['id']]=result
                    persist()
        checks=[completed[case['id']] for case in cases]
        report=TestReport(all(c['status']=='passed' for c in checks),checks,
                          any(c['actual'].get('simulation_executed',False) for c in checks))
        write_json(output/'report.json',{**report.to_dict(),'complete':True})
        return report
