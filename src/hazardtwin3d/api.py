"""Stable scene reconstruction interface over the restored compiler."""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.resources import as_file
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from .config import ModelConfig, PromptConfig, read_json
from .errors import (HazardTwinError, InputError, ModelError, RuleViolationError, SceneValidationError)
from .profiles import get_profile, catalog_path
from .results import ReconstructionResult
from .rules import load_rules, evaluate_rules

_ENV_LOCK=threading.RLock()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def _hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


@contextmanager
def _asset_environment(runtime, extra=None):
    # Existing asset lookup reads environment variables. Serialize this small legacy boundary.
    with _ENV_LOCK:
        changes=dict(extra or {})
        if runtime:
            for key,field in [('OMNIGIBSON_DATA_PATH','behavior_assets'),('SYNBODY_ASSETS_PATH','synbody_assets'),('HAZARDARENA_ASSETS_PATH','hazardarena_assets')]:
                value=getattr(runtime,field)
                if value:changes[key]=str(Path(value).expanduser().resolve())
        before={key:os.environ.get(key) for key in changes}
        try:
            os.environ.update(changes);yield
        finally:
            for key,value in before.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value


def load_catalog(preset, value=None):
    from .reconstruction.io import load_asset_catalog
    from .reconstruction.schema import validate_asset_catalog
    if value is not None:
        catalog=copy.deepcopy(value) if isinstance(value,dict) else load_asset_catalog(Path(value).expanduser().resolve())
    elif Path(preset.catalog).is_file(): catalog=load_asset_catalog(Path(preset.catalog).resolve())
    else:
        with as_file(catalog_path(preset)) as path: catalog=load_asset_catalog(path)
    validate_asset_catalog(catalog)
    return catalog


def validate_plugins(rules, plugins):
    ids={r['id'] for r in rules['constraints']}
    for plugin in plugins:
        rid=getattr(plugin,'rule_id',None)
        if not isinstance(rid,str) or not rid or rid in ids or getattr(plugin,'phase',None) not in {'spec','resolved','runtime'} or not callable(getattr(plugin,'validate',None)):
            raise InputError('Rule plugins need unique rule_id, phase and validate(context)')
        ids.add(rid)


def reconstruct(*, image=None, text=None, prompt=None, scene_spec=None, profile='custom',
                rules=None, models=None, prompts=None, asset_catalog=None, assets=None, output_dir,
                render=None, runtime=None, rule_plugins=(), max_attempts=None, scene_id=None, engine=None):
    """Image generation uses the original two-agent engine; specs compile without agents.

    Text/prompt are additional instructions for an image, never a replacement engine.
    """
    if render is not None and type(render) is not bool: raise InputError('render must be boolean')
    plugins=tuple(rule_plugins); rules=load_rules(rules);validate_plugins(rules,plugins)
    if scene_spec is None:
        from .integrations.dual_agent import reconstruct_image
        return reconstruct_image(image=image,text=text,prompt=prompt,profile=profile,rules=rules,
            models=models,prompts=prompts,asset_catalog=asset_catalog,assets=assets,output_dir=output_dir,
            render=render,runtime=runtime,rule_plugins=plugins,max_attempts=max_attempts,scene_id=scene_id,engine=engine)
    if image is not None or text or prompt: raise InputError('scene_spec cannot be combined with image, text or prompt')
    with _asset_environment(runtime):
        return _compile_spec(scene_spec,profile,rules,asset_catalog,assets,output_dir,bool(render),runtime,plugins,scene_id)


def _compile_spec(value,profile,rules,asset_catalog,assets,output_dir,render,runtime,plugins,scene_id):
    from . import __version__
    from .reconstruction.compiler import compile_scene
    preset=get_profile(profile);spec=read_json(value)
    if not isinstance(spec,dict): raise InputError('scene_spec must be an object')
    authored=spec.get('scene_profile','generic')
    if preset.scene_profile!='generic' and authored not in ('generic',preset.scene_profile): raise InputError('scene_spec profile conflicts with requested profile')
    if preset.scene_profile=='generic' and authored!='generic':preset=get_profile(authored)
    scene_id=scene_id or spec.get('scene_id')
    if not isinstance(scene_id,str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',scene_id): raise InputError('Invalid scene_id')
    if spec.get('scene_id')!=scene_id: raise InputError('scene_id differs from the provided spec')
    catalog=load_catalog(preset,asset_catalog)
    output=Path(output_dir).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):raise InputError(f'Output directory is not empty: {output}')
    output.mkdir(parents=True,exist_ok=True)
    if assets is not None:
        from .assets.catalog import prepare_catalog
        catalog=prepare_catalog(catalog,assets,output)
    request={'package_version':__version__,'mode':'spec','scene_id':scene_id,'profile':preset.name,
             'rules_sha256':_hash(rules),'catalog_sha256':_hash(catalog),'created_at':datetime.now(timezone.utc).isoformat()}
    write_json(output/'request.json',request);write_json(output/'rules.resolved.json',rules);write_json(output/'asset_catalog.json',catalog)
    report=None
    try:
        spec['scene_profile']=preset.scene_profile
        resolved=compile_scene(spec,copy.deepcopy(catalog),repair_scenario_geometry=True,repair_layout_geometry=preset.scene_profile!='generic')
        categorized=copy.deepcopy(spec)
        categories={o['id']:o.get('semantic_category',o.get('category')) for o in resolved['objects']}
        for obj in categorized['objects']:obj['category']=categories.get(obj['id'])
        report=evaluate_rules(rules,spec=categorized,resolved=resolved,request=request,plugins=plugins)
        if report['status']=='failed':raise RuleViolationError('Static acceptance rules failed; see rules.report.json')
        for name,data in [('scene_spec',spec),('resolved_scene',resolved),('scene_config',resolved['omnigibson_config'])]:write_json(output/(name+'.json'),data)
        write_json(output/'provenance.json',{'mode':'spec','visual_evidence':False,'framework_repairs':resolved.get('framework_repairs',resolved.get('geometry_adjustments',[]))})
        write_json(output/'assets.manifest.json',{'catalog_sha256':_hash(catalog),'objects':resolved['objects'],'note':'References only; not a portable asset bundle.'})
        if render:
            from .runtime import render as render_scene
            measured=render_scene(output/'resolved_scene.json',runtime=runtime)
            report=evaluate_rules(rules,spec=categorized,resolved=resolved,runtime=measured,request=request,plugins=plugins)
            if report['status']=='failed':raise RuleViolationError('Runtime acceptance rules failed')
        validation={'schema_version':'1.0','status':report['status'],'static_validation':'passed','runtime_validation':'passed' if render else 'not_run',
                    'independent_audit':'not_applicable_spec_compile','rules':report['status'],'attempts':1,'simulation_executed':render}
        write_json(output/'rules.report.json',report);write_json(output/'validation.json',validation)
        return ReconstructionResult(scene_id,preset.name,output,validation)
    except Exception as exc:
        if report is not None:write_json(output/'rules.report.json',report)
        error=exc if isinstance(exc,HazardTwinError) else SceneValidationError(str(exc))
        write_json(output/'validation.json',{'status':'failed','error_code':error.code,'error':str(error)})
        if error is exc:raise
        raise error from exc


def validate_scene(scene, *, rules, rule_plugins=()):
    """Re-check saved final scene artifacts without calling a model or simulator."""
    directory=Path(getattr(scene,'output_dir',scene)).resolve()
    spec=read_json(directory/'scene_spec.json');resolved=read_json(directory/'resolved_scene.json')
    categories={o['id']:o.get('semantic_category',o.get('category')) for o in resolved['objects']}
    for obj in spec['objects']:obj['category']=categories.get(obj['id'])
    measured=None
    runtime_dir=directory/'render'
    fingerprint=runtime_dir/'source.sha256'
    if fingerprint.is_file():
        if fingerprint.read_text().strip()!=hashlib.sha256((directory/'resolved_scene.json').read_bytes()).hexdigest():
            raise InputError('Saved runtime evidence belongs to a different scene; render again into a new output directory')
        measured={p.stem:read_json(p) for p in runtime_dir.glob('*.json') if p.stem in {
            'runtime_validation','manipulation_validation','water_control_verification','hand_initial_evidence','human_initial_evidence'}}
    return evaluate_rules(load_rules(rules),spec=spec,resolved=resolved,runtime=measured,request=read_json(directory/'request.json'),plugins=rule_plugins)
