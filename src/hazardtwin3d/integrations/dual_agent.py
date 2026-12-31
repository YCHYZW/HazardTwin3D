"""Configuration/asset/rule boundary around the unchanged MultiSceneAgents engine.

No replacement generator, auditor, patcher or revision loop lives in this module.
"""
import copy
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from ..api import write_json, load_catalog, _hash, _asset_environment
from ..config import ModelConfig, PromptConfig, RuntimeConfig, EngineConfig, read_json
from ..errors import InputError, AgentEngineError, AuditRejectedError, RuleViolationError, RuntimeUnavailableError
from ..profiles import get_profile
from ..results import ReconstructionResult
from ..rules import evaluate_rules
from ..reconstruction.multi_agent import MultiSceneAgents


class ConfiguredAgents(MultiSceneAgents):
    """Append explicit application inputs before the original engine budgets each call."""
    def __init__(self,*args,requirements,**kwargs):
        super().__init__(*args,**kwargs)
        self.requirements=requirements

    def _complete(self,client,messages,max_tokens,directory=None,stage=None,attempt=None):
        role='generator' if client is self.generator else 'auditor'
        extra=self.requirements.get(role)
        if extra:
            messages=copy.deepcopy(messages)
            messages.append({'role':'user','content':'ADDITIONAL APPLICATION REQUIREMENTS (do not weaken the original engine contract):\n'+json.dumps(extra,ensure_ascii=False)})
        return super()._complete(client,messages,max_tokens,directory,stage,attempt)


class AcceptanceRenderer:
    """Use the renderer callback already supplied by the source engine; add hard rules."""
    def __init__(self,runtime,rules,plugins,request):
        self.runtime=runtime or RuntimeConfig();self.timeout_s=self.runtime.timeout_s
        self.rules,self.plugins,self.request=rules,plugins,request

    def __call__(self,resolved_path,output_dir):
        from ..runtime import _python
        from ..reconstruction.single_agent import SubprocessRenderer
        resolved=read_json(resolved_path);spec=read_json(Path(resolved_path).with_name('scene_spec.json'))
        categorized=copy.deepcopy(spec)
        categories={o['id']:o.get('semantic_category',o.get('category')) for o in resolved['objects']}
        for obj in categorized['objects']:obj['category']=categories.get(obj['id'])
        report=evaluate_rules(self.rules,spec=categorized,resolved=resolved,request=self.request,plugins=self.plugins)
        destination=Path(resolved_path).with_name('rules.report.json')
        write_json(destination,report)
        if report['status']=='failed':raise ValueError('Deterministic rules failed: '+json.dumps(report,ensure_ascii=False))
        # Original engine may retry a failed tool in the same round directory.
        output_dir=Path(output_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            archive=output_dir.parent/'render_failures';archive.mkdir(exist_ok=True)
            shutil.move(str(output_dir),str(archive/f'attempt_{len(list(archive.iterdir())):03d}'))
        SubprocessRenderer(python=_python(self.runtime),timeout_s=self.timeout_s)(Path(resolved_path),output_dir)
        measured={'runtime_validation':read_json(output_dir/'runtime_validation.json')}
        for name in ('manipulation_validation','water_control_verification','hand_initial_evidence','human_initial_evidence'):
            if (output_dir/(name+'.json')).is_file():measured[name]=read_json(output_dir/(name+'.json'))
        if self.runtime.full_mesh and measured.get('manipulation_validation',{}).get('status')!='passed':
            raise ValueError('Requested full-mesh validation did not pass')
        report=evaluate_rules(self.rules,spec=categorized,resolved=resolved,runtime=measured,request=self.request,plugins=self.plugins)
        write_json(destination,report)
        if report['status']!='passed':raise ValueError('Runtime rules failed: '+json.dumps(report,ensure_ascii=False))


def _image(path):
    if path is None:raise InputError('The original dual-agent engine requires an image. text/prompt only supplement that image; use scene_spec for offline compilation.')
    path=Path(path).expanduser().resolve()
    if not path.is_file() or path.stat().st_size>20*1024*1024:raise InputError('Image must exist and be at most 20 MiB')
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as img:
            if img.format not in {'PNG','JPEG'} or img.width*img.height>40_000_000:raise InputError('Use PNG/JPEG up to 40 megapixels')
            img.verify()
    except (OSError,UnidentifiedImageError,Image.DecompressionBombError) as exc:raise InputError('Image cannot be decoded') from exc
    return path


def reconstruct_image(*,image,text,prompt,profile,rules,models,prompts,asset_catalog,assets,output_dir,render,runtime,rule_plugins,max_attempts,scene_id,engine):
    from .. import __version__
    from ..runtime import doctor, runtime_environment
    reference=_image(image)
    if render is False:raise InputError('The original dual-agent engine requires rendering and independent audit; render=false is available only for scene_spec compilation')
    for value in (text,prompt):
        if value is not None and not isinstance(value,str):raise InputError('text and prompt must be strings')
    options=EngineConfig.from_value(engine)
    if max_attempts is not None:
        if engine is not None:raise InputError('Use engine.generation_attempts instead of combining engine and max_attempts')
        options=replace(options,generation_attempts=max_attempts)
    if not isinstance(models,ModelConfig):models=ModelConfig.from_file(models) if models is not None else ModelConfig.from_env()
    if not isinstance(prompts,PromptConfig):prompts=PromptConfig.from_file(prompts) if prompts is not None else PromptConfig()
    generator=models.generator.client();auditor=(models.auditor or models.generator).client()
    scene_id=scene_id or re.sub('[^A-Za-z0-9_]','_',reference.stem)
    if not scene_id or not scene_id[0].isalpha():scene_id='scene_'+scene_id
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',scene_id):raise InputError('Invalid scene_id')
    preset=get_profile(profile);catalog=load_catalog(preset,asset_catalog)
    output=Path(output_dir).expanduser().resolve()
    # Registered profile instructions supplement explicit scene requirements.
    profile_prompt=preset.prompt if preset.name not in {'fire','electrical','falling','water','hand','human','custom'} else ''
    context={'text':text or '', 'prompt':prompt or '', 'prompts':asdict(prompts),'rules':rules,
             'models':models.to_dict(),'image_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),
             'scene_id':scene_id,'profile':preset.name,'catalog_sha256':_hash(catalog),'assets':assets,'runtime':asdict(runtime or RuntimeConfig()),
             'plugins':[{'id':p.rule_id,'version':str(getattr(p,'version','unspecified'))} for p in rule_plugins]}
    if profile_prompt: context['profile_prompt']=profile_prompt
    fingerprint=_hash(context)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        saved=output/'request.json'
        compatible=saved.is_file() and read_json(saved).get('input_fingerprint')==fingerprint
        if not options.resume:
            raise InputError('Output is not empty; use resume or a new output directory')
        if not compatible:
            from ..reconstruction.existing_review import published_scene
            checkpoint=read_json(output/'checkpoint.json') if (output/'checkpoint.json').is_file() else {}
            if not options.reaudit_existing or published_scene(output,reference,preset.scene_profile,checkpoint) is None:
                raise InputError('Output is not empty or resume inputs changed or scene identity cannot be verified; use a new output directory')
            if saved.is_file():
                history=output/'request_history';history.mkdir(exist_ok=True)
                shutil.copy2(saved,history/f'{len(list(history.iterdir())):04d}.json')
    # Fail before spending model calls when no simulator is available.
    if not doctor(runtime=runtime)['ok']:raise RuntimeUnavailableError('Dual-agent reconstruction requires the simulator; run hazardtwin3d doctor')
    output.mkdir(parents=True,exist_ok=True)
    if assets is not None:
        from ..assets.catalog import prepare_catalog
        catalog=prepare_catalog(catalog,assets,output)
    staged=output/'input'/f'{scene_id}{reference.suffix.lower()}'
    staged.parent.mkdir(exist_ok=True)
    if staged!=reference:shutil.copy2(reference,staged)
    request={'package_version':__version__,'mode':'dual_agent','engine':'MultiSceneAgents','input_fingerprint':fingerprint,
             **context,'engine_options':asdict(options),'visual_evidence':True}
    write_json(output/'request.json',request);write_json(output/'rules.resolved.json',rules)
    common={k:v for k,v in {'profile_prompt':profile_prompt,'text':text,'prompt':prompt,'acceptance_rules':rules if rules['constraints'] else None}.items() if v}
    requirements={}
    for role in ('generator','auditor'):
        item=copy.deepcopy(common)
        additions=([prompts.generator,prompts.vision,prompts.planner,prompts.repair] if role=='generator' else [prompts.auditor])
        if any(additions):item['custom_instructions']='\n'.join(v for v in additions if v)
        if item:requirements[role]=item
    cache=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'hazardtwin3d'
    environment=runtime_environment(runtime)
    # Preserve original preview policy; runtime_environment's evaluator default is unrelated.
    environment['HAZARD_EFFECT_PREVIEW']=os.environ.get('HAZARD_EFFECT_PREVIEW','1')
    environment['SYNBODY_SELECTION_STATE_DIR']=str(cache/'asset_selection')
    environment['COOKWARE_SELECTION_STATE_DIR']=str(cache/'asset_selection')
    with _asset_environment(runtime,environment):
        agents=ConfiguredAgents(generator,auditor,catalog,AcceptanceRenderer(runtime,rules,rule_plugins,request),
                                profile=preset.scene_profile,object_budget=options.object_budget,
                                custom_asset_budget=options.custom_asset_budget,requirements=requirements)
        try:
            agents.run(staged,output,max_revisions=options.max_revisions,generation_attempts=options.generation_attempts,
                       max_model_calls=options.max_model_calls,max_seconds=options.max_seconds,resume=options.resume,
                       resource_dir=cache/'resources',reaudit_existing=options.reaudit_existing)
        except Exception as exc:
            # Keep original checkpoint, round files and failure diagnosis unchanged.
            write_json(output/'package_failure.json',{'error_code':'AGENT_ENGINE_FAILED','error_type':type(exc).__name__,
                'message':'Original agent engine stopped; inspect multi_manifest.json, checkpoint.json and round artifacts.'})
            raise AgentEngineError(f'Original dual-agent engine stopped ({type(exc).__name__}); see {output}') from exc
    engine_validation=read_json(output/'validation.json')
    write_json(output/'engine.validation.json',engine_validation)
    audit=read_json(output/'audit_report.json')
    if engine_validation.get('status')!='accepted' or engine_validation.get('independent_audit')!='accepted' or audit.get('needs_revision') is not False:
        raise AuditRejectedError(f'Original auditor did not accept the scene; see {output / "multi_manifest.json"}')
    # Rules may be added after a resume; always recheck published final evidence.
    from ..api import validate_scene
    resolved_path=output/'resolved_scene.json'
    (output/'render/source.sha256').write_text(hashlib.sha256(resolved_path.read_bytes()).hexdigest()+'\n')
    report=validate_scene(output,rules=rules,rule_plugins=rule_plugins)
    write_json(output/'rules.report.json',report)
    if report['status']!='passed':raise RuleViolationError('Final published scene fails application acceptance rules')
    validation={**engine_validation,'status':'passed','engine_status':'accepted','rules':'passed','simulation_executed':True}
    write_json(output/'package.validation.json',validation)
    write_json(output/'provenance.json',{'mode':'dual_agent','visual_evidence':True,'engine_source_manifest':'engine_source_manifest.json','original_engine_status':'accepted'})
    write_json(output/'assets.manifest.json',{'objects':read_json(resolved_path)['objects'],'note':'Asset references; not a portable bundle.'})
    return ReconstructionResult(scene_id,preset.name,output,validation)
