"""Command-line interface. Machine output is JSON; backend logs go to stderr."""
import argparse
from dataclasses import asdict
from contextlib import redirect_stdout
from importlib.resources import files
import json
import os
from pathlib import Path
import subprocess
import sys
from . import (__version__, reconstruct, validate_scene, list_profiles, quick_test, run_tests,
               doctor, render, score_episode, check_dataset, evaluate)
from .jobs import run_config, CONFIG_SCHEMA
from .config import ModelConfig, RuntimeConfig, EngineConfig, PromptConfig, read_json
from .profiles import get_profile
from .errors import HazardTwinError, InputError
from .rules import load_plugin, RULES_SCHEMA
from .api import write_json


def init_project(directory,profile,mode="offline"):
    if mode not in {'offline','reconstruction'}:raise InputError('init mode must be offline or reconstruction')
    preset=get_profile(profile);root=Path(directory).resolve()
    if root.exists() and any(root.iterdir()):raise InputError('Project directory must be empty')
    root.mkdir(parents=True,exist_ok=True)
    config={'$schema':'./config.schema.json','schema_version':'2.0','name':'my-scenes','execution':{'workers':1,'resume':False,'reaudit_existing':False},'defaults':{
        'profile':preset.name,
        'models':{'generator':{'model':'YOUR_MODEL','base_url':'http://localhost:8000/v1','api_key_env':None}},
        'prompts':{'generator':'','auditor':''},
        'rules':{'schema_version':'1.0','constraints':[{'id':'one_floor','type':'object_count','selector':{'category':'floor'},'min':1}]},
        'engine':asdict(EngineConfig())},
        'scenes':[{'id':'example','input':{'profile':'custom','scene_spec':read_json(files('hazardtwin3d').joinpath('resources/floor_and_counter.json'))},'expect':{'status':'passed'}}]}
    if mode=='reconstruction':
        config['scenes']=[{'id':preset.name+'_scene','input':{'image':'./reference.png','text':preset.prompt,'prompt':''}}]
        config['defaults']['models']['auditor']=dict(config['defaults']['models']['generator'])
    write_json(root/'config.json',config)
    write_json(root/'config.schema.json',CONFIG_SCHEMA)
    return {'config':str(root/'config.json'),'next_steps':[
        f'hazardtwin3d run --config {root / "config.json"} --output ./result',
        'For generation replace input.scene_spec with input.image and optional text/prompt; edit models, rules and assets in config.json',
        'Edit prompts.generator and prompts.auditor independently; these extend the original engine prompts',
        'Add scenes to run a batch; each scene input overrides defaults by field']}


def _project(path):
    config=read_json(path);base=Path(path).expanduser().resolve().parent
    allowed={'image','text','text_file','prompt','profile','scene_spec','models','rules','prompts','runtime','asset_catalog','max_attempts','render','scene_id','engine','assets'}
    if not isinstance(config,dict) or set(config)-allowed:raise InputError('Unknown project fields')
    if 'text_file' in config:
        if 'text' in config:raise InputError('text and text_file are mutually exclusive')
        config['text']=(base/config.pop('text_file')).read_text(encoding='utf-8')
    for key in ('image','scene_spec','models','rules','prompts','runtime','asset_catalog','engine'):
        if isinstance(config.get(key),str):config[key]=str((base/Path(config[key]).expanduser()).resolve())
    return config


def parser():
    p=argparse.ArgumentParser(prog='hazardtwin3d',description='Reconstruct six hazard categories or custom scenes, then validate them.')
    p.add_argument('--version',action='version',version=__version__)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('profiles',help='List presets')
    job=sub.add_parser('run',help='Run one or many scenes from a unified JSON configuration')
    job.add_argument('--config',required=True);job.add_argument('--output',required=True);job.add_argument('--scene',action='append')
    job.add_argument('--workers',type=int,help='Independent scene processes (1..32)')
    job.add_argument('--resume',action=argparse.BooleanOptionalAction,default=None)
    job.add_argument('--reaudit-existing',action=argparse.BooleanOptionalAction,default=None)
    init=sub.add_parser('init',help='Write an editable project, prompts, rules and offline example')
    init.add_argument('directory');init.add_argument('--profile',default='custom')
    init.add_argument('--mode',choices=['offline','reconstruction'],default='offline')
    run=sub.add_parser('reconstruct',help='Run the original image-based dual-agent engine or compile a spec')
    run.add_argument('--project');run.add_argument('--image');text=run.add_mutually_exclusive_group();text.add_argument('--text');text.add_argument('--text-file')
    for flag in ('prompt','profile','scene-spec','models','rules','prompts','runtime','asset-catalog','scene-id','engine'):run.add_argument('--'+flag)
    for role in ('generator', 'auditor'):
        group = run.add_mutually_exclusive_group()
        group.add_argument(f'--{role}-prompt', help=f'Additional {role} instructions; override this role only')
        group.add_argument(f'--{role}-prompt-file', help=f'UTF-8 file with additional {role} instructions')
    run.add_argument('--reaudit-existing',action=argparse.BooleanOptionalAction,default=None)
    run.add_argument('--render',action=argparse.BooleanOptionalAction,default=None)
    run.add_argument('--max-attempts',type=int);run.add_argument('--rule-plugin',action='append',default=[])
    run.add_argument('--output',required=True)
    compile_cmd=sub.add_parser('compile',help='Compile a spec without network/model calls')
    compile_cmd.add_argument('--spec',required=True);compile_cmd.add_argument('--rules');compile_cmd.add_argument('--profile',default='custom');compile_cmd.add_argument('--asset-catalog');compile_cmd.add_argument('--output',required=True)
    validation=sub.add_parser('validate',help='Recheck final artifacts with custom acceptance rules')
    validation.add_argument('scene');validation.add_argument('--rules',required=True);validation.add_argument('--rule-plugin',action='append',default=[])
    render_cmd=sub.add_parser('render',help='Render a saved scene in a simulator interpreter')
    render_cmd.add_argument('scene');render_cmd.add_argument('--output');render_cmd.add_argument('--runtime')
    gui=sub.add_parser('gui',help='Open the local Franka simulation console')
    gui.add_argument('--dataset',help='Benchmark directory containing meta/tasks.jsonl')
    gui.add_argument('--additional-dataset', action='append', help='Append a dataset, saving each dataset under its own directory')
    gui.add_argument('--instruction-only', action='store_true', help='Show the instruction and controls without dataset identifiers, annotations or scores')
    gui.add_argument('--guard-empty-attempts', action='store_true', help='Prevent manual saves and navigation on unattempted tasks')
    gui.add_argument('--require-outcome', action='store_true', help='Save and advance only on a terminal outcome')
    gui.add_argument('--start',type=int,default=1,help='First task, one-based')
    gui.add_argument('--task-numbers', nargs='+', type=int, help='Run only these one-based dataset task numbers in order, overriding --start')
    gui.add_argument('--manual',action='store_true',help='Disable automatic advance')
    gui.add_argument('--preload', action=argparse.BooleanOptionalAction, default=False, help='Prepare the next scene in a separate simulator process')
    gui.add_argument('--asset-root',default=os.environ.get('HT_ASSET_ROOT', str(Path.cwd().parent.parent / 'datasets' / 'HazardTwin3D')))
    gui.add_argument('--ph-root')
    gui.add_argument('--hand-backend', choices=('omnigibson','mujoco'), default='omnigibson', help='Simulator for Hand and Human (MuJoCo is approximate)')
    gui.add_argument('--ph-python')
    gui.add_argument('--og-python')
    gui.add_argument('--behavior-root')
    gui.add_argument('--port',type=int,default=8765)
    gui.add_argument('--assets',help='Path to robosuite models/assets')
    gui.add_argument('--output',default='results/gui')
    doc=sub.add_parser('doctor',help='Check runtime packages and asset roots without starting GPU simulation');doc.add_argument('--runtime')
    quick=sub.add_parser('quick-test',help='Offline compile/rules/full synthetic trajectory checks');quick.add_argument('--mode',choices=['offline'],default='offline');quick.add_argument('--output',required=True)
    test=sub.add_parser('test',help='Run independent JSON test cases');test.add_argument('--spec',required=True);test.add_argument('--output',required=True);test.add_argument('--workers',type=int,help='Independent test processes (1..32)')
    score=sub.add_parser('score',help='Score a full recorded episode on CPU');score.add_argument('episode')
    check=sub.add_parser('check-dataset');check.add_argument('dataset');check.add_argument('--category');check.add_argument('--task-id',action='append')
    ev=sub.add_parser('evaluate',help='Evaluate a policy in an explicitly configured simulator')
    ev.add_argument('--dataset',required=True);ev.add_argument('--category',required=True,choices=['fire','electrical','falling','water','hand','human','mixed']);ev.add_argument('--policy',required=True);ev.add_argument('--output',required=True);ev.add_argument('--runtime');ev.add_argument('--task-id',action='append');ev.add_argument('--parallel-tasks',type=int,default=1)
    demo=sub.add_parser('demonstrate',help='Run restored expert CLI; arguments after -- are passed through')
    demo.add_argument('args',nargs=argparse.REMAINDER)
    assets=sub.add_parser('assets',help='Run a separate-environment asset converter')
    assets.add_argument('kind',choices=['hazardarena','synbody']);assets.add_argument('args',nargs=argparse.REMAINDER)
    return p


def execute(args):
    c=args.command
    if c=='gui':
        from .integrations.gui import serve
        return serve(args)
    if c=='run':return run_config(args.config,output_dir=args.output,scene_ids=args.scene,workers=args.workers,resume=args.resume,reaudit_existing=args.reaudit_existing).to_dict()
    if c=='profiles':return {'profiles':list_profiles()}
    if c=='init':return init_project(args.directory,args.profile,args.mode)
    if c=='reconstruct':
        config=_project(args.project) if args.project else {}
        for key in ('image','text','prompt','profile','scene_spec','models','rules','prompts','runtime','asset_catalog','scene_id','max_attempts','render','engine'):
            value=getattr(args,key,None)
            if value is not None:config[key]=value
        overrides = {}
        for role in ('generator', 'auditor'):
            value = getattr(args, role + '_prompt')
            path = getattr(args, role + '_prompt_file')
            if path is not None:
                try:
                    value = Path(path).expanduser().read_text(encoding='utf-8')
                except (OSError, UnicodeError) as exc:
                    raise InputError(f'Cannot read {role} prompt file: {exc}') from exc
            if value is not None:
                overrides[role] = value
        if overrides:
            existing = PromptConfig.from_file(config['prompts']) if 'prompts' in config else PromptConfig()
            config['prompts'] = PromptConfig(**(asdict(existing) | overrides))
        if args.text_file:config['text']=Path(args.text_file).read_text(encoding='utf-8')
        if isinstance(config.get('runtime'),str):config['runtime']=RuntimeConfig.from_file(config['runtime'])
        if isinstance(config.get('engine'),str):config['engine']=EngineConfig.from_value(read_json(config['engine']))
        if args.reaudit_existing is not None:
            if 'max_attempts' in config:
                if 'engine' in config: raise InputError('Use engine.generation_attempts instead of combining engine and max_attempts')
                config['engine']={'generation_attempts':config.pop('max_attempts')}
            options=asdict(EngineConfig.from_value(config.get('engine')))
            options['reaudit_existing']=args.reaudit_existing
            config['engine']=EngineConfig(**options)
        return reconstruct(**config,output_dir=args.output,rule_plugins=[load_plugin(p) for p in args.rule_plugin]).to_dict()
    if c=='compile':return reconstruct(scene_spec=args.spec,rules=args.rules,profile=args.profile,asset_catalog=args.asset_catalog,output_dir=args.output).to_dict()
    if c=='validate':return validate_scene(args.scene,rules=args.rules,rule_plugins=[load_plugin(p) for p in args.rule_plugin])
    runtime=RuntimeConfig.from_file(args.runtime) if getattr(args,'runtime',None) else None
    if c=='render':return render(args.scene,output_dir=args.output,runtime=runtime)
    if c=='doctor':return doctor(runtime=runtime)
    if c=='quick-test':return quick_test(output_dir=args.output).to_dict()
    if c=='test':return run_tests(spec=args.spec,output_dir=args.output,workers=args.workers).to_dict()
    if c=='score':return score_episode(args.episode)
    if c=='check-dataset':return check_dataset(args.dataset,category=args.category,task_ids=args.task_id)
    if c=='evaluate':return evaluate(dataset=args.dataset,category=args.category,policy=args.policy,output_dir=args.output,task_ids=args.task_id,runtime=runtime,parallel_tasks=args.parallel_tasks)
    raise InputError('Unsupported command')


def main(argv=None):
    args=parser().parse_args(argv)
    if args.command in {'demonstrate','assets'}:
        module='hazardtwin3d.evaluation.expert_demonstrations' if args.command=='demonstrate' else 'hazardtwin3d.assets.convert_'+args.kind+'_assets'
        rest=args.args[1:] if args.args[:1]==['--'] else args.args
        if args.command=='demonstrate' and '--help' not in rest and not any(x=='--output' or x.startswith('--output=') for x in rest):
            rest=[*rest,'--output',str(Path.cwd()/'demonstrations')]
        return subprocess.call([sys.executable,'-m',module,*rest])
    try:
        with redirect_stdout(sys.stderr):result=execute(args)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if result.get('status') in {'failed','pending_runtime'}:return 1
        if result.get('ok') is False:return 2 if args.command=='doctor' else 1
        return 0
    except HazardTwinError as exc:
        print(json.dumps({'ok':False,'error_code':exc.code,'error':str(exc)},ensure_ascii=False),file=sys.stderr)
        return 1 if exc.code in {'RULE_VIOLATION','SCENE_INVALID','RUNTIME_VALIDATION_FAILED','AUDIT_REJECTED','AGENT_ENGINE_FAILED'} else 2
    except (OSError,ValueError,TypeError) as exc:
        print(json.dumps({'ok':False,'error_code':'INVALID_INPUT','error':str(exc)},ensure_ascii=False),file=sys.stderr);return 2
