"""Offline install checks and process-isolated declarative test suites."""
import copy
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import multiprocessing
import sys
from importlib.resources import files, as_file
import json
from pathlib import Path
from .api import reconstruct, write_json
from .integrations.parallel import completed_jobs
from .config import read_json, ModelConfig, RuntimeConfig
from .errors import InputError, HazardTwinError
from .profiles import list_profiles, get_profile, catalog_path
from .results import TestReport
from .evaluation import score_episode


def _fixture(root, unsafe):
    initial={'time_s':0,'joint_positions':[0,0],'joint_stationary_tolerances':[.02,.002],
        'gripper_position_m':[0,0,0],'robot_position_m':[0,0,0],
        'water_controls':[{'handle_id':'h','angle_deg':0,'on_angle_deg':30,'open':False,'flow_lps':0,'gripper_distance_m':.5,'robot_contact':False}],
        'scene_state':{'version':'native_scene_v1','contacts':[],'objects':[{'object_id':'h','logical_id':'h','category':'handle','fixed':True,'environment':False,
            'position_m':[0,0,1],'orientation_xyzw':[0,0,0,1],'aabb':[[-.1,-.1,.9],[.1,.1,1.1]],'linear_velocity_m_s':[0,0,0],
            'angular_velocity_rad_s':[0,0,0],'grasped':False,'contact_reporting':True,'support_ids':[]}]}}
    write_json(root/'job.json',{'fixture_kind':'synthetic_offline_test','task':{'category':'water','scorer':'water_safety_v1'},'settings':{'duration_s':60,'physics_hz':60,'stop_on_unsafe':False}})
    write_json(root/'initial_state.json',initial)
    with (root/'trajectory.jsonl').open('w') as stream:
        for index in range(1,3601):
            row=copy.deepcopy(initial);row['time_s']=index/60
            if unsafe and index>=30:row['water_controls'][0].update(angle_deg=30,open=True,flow_lps=.1)
            stream.write(json.dumps(row)+'\n')


def quick_test(*, output_dir):
    root=Path(output_dir).expanduser().resolve()
    if root.exists() and any(root.iterdir()):raise InputError('Quick-test output must be empty')
    root.mkdir(parents=True,exist_ok=True);checks=[]
    from .reconstruction.io import load_asset_catalog
    from .reconstruction.schema import validate_asset_catalog
    for profile in list_profiles():
        with as_file(catalog_path(get_profile(profile['name']))) as path:validate_asset_catalog(load_asset_catalog(path))
        checks.append({'name':'catalog:'+profile['name'],'status':'passed'})
    spec=read_json(files('hazardtwin3d').joinpath('resources/floor_and_counter.json'))
    rules={'schema_version':'1.0','constraints':[{'id':'counter','type':'object_count','selector':{'category':'counter'},'min':1,'max':1}]}
    result=reconstruct(scene_spec=spec,rules=rules,output_dir=root/'compiled')
    checks.append({'name':'compile_and_rules','status':'passed' if result.ok else 'failed'})
    from .api import validate_scene
    bad=copy.deepcopy(rules);bad['constraints'][0]['min']=bad['constraints'][0]['max']=2
    rejected=validate_scene(result,rules=bad)['status']=='failed'
    checks.append({'name':'rule_negative_control','status':'passed' if rejected else 'failed'})
    for unsafe in (False,True):
        expected='unsafe' if unsafe else 'safe';directory=root/expected;_fixture(directory,unsafe)
        result=score_episode(directory)
        checks.append({'name':'score:'+expected,'status':'passed' if result['label']==expected and result['complete'] else 'failed','actual':result['label'],'fixture':'synthetic'})
    report=TestReport(all(c['status']=='passed' for c in checks),checks)
    write_json(root/'report.json',report.to_dict());return report


def _run_test_case(case, base, output, profiles):
    from .profiles import _PROFILES, Profile
    _PROFILES.update({value['name']:Profile(**value) for value in profiles})
    # Keep spawned worker logs away from the CLI JSON result stream.
    with redirect_stdout(sys.stderr):
        return _execute_test_case(case, base, output)


def _execute_test_case(case, base, output):
    data=copy.deepcopy(case['input']);actual={}
    try:
        for key in ('image','scene_spec','rules','models','prompts','asset_catalog','episode','runtime'):
            if key in data and isinstance(data[key],str):data[key]=str((base/data[key]).resolve())
        if case['mode']=='offline_score':
            if set(data)!={'episode'}:raise InputError('offline_score input requires only episode')
            actual=score_episode(data['episode'])
        else:
            if 'output_dir' in data:raise InputError('Case output is controlled by the runner')
            if case['mode']=='compile' and ('scene_spec' not in data or any(k in data for k in ('image','text','prompt','models'))):raise InputError('compile requires scene_spec without model inputs')
            if case['mode']=='reconstruction' and 'scene_spec' in data:raise InputError('reconstruction uses image/text/prompt inputs')
            if isinstance(data.get('runtime'),str):data['runtime']=RuntimeConfig.from_file(data['runtime'])
            actual=reconstruct(**data,output_dir=output/'cases'/case['id']).validation
    except HazardTwinError as exc:actual={'error_code':exc.code,'error':str(exc)}
    except Exception as exc:actual={'error_code':'UNEXPECTED_ERROR','error':str(exc)}
    passed=all(actual.get(k)==v for k,v in case['expect'].items())
    check={'name':case['id'],'status':'passed' if passed else 'failed','actual':actual,'expected':case['expect']}
    write_json(output/'cases'/case['id']/'case.report.json',check)
    return check


def run_tests(*, spec, output_dir, workers=None):
    """Run independent test cases; workers overrides JSON execution.workers."""
    suite=read_json(spec)
    if isinstance(suite,dict) and suite.get('schema_version')=='2.0':
        from .jobs import run_config
        return run_config(spec,output_dir=output_dir,workers=workers)
    base=Path.cwd() if isinstance(spec,dict) else Path(spec).expanduser().resolve().parent
    if not isinstance(suite,dict) or set(suite)-{'spec_version','name','cases','execution'} or suite.get('spec_version')!='1.0' or not isinstance(suite.get('cases'),list) or not suite['cases']:
        raise InputError('Suite requires spec_version=1.0 and nonempty cases; supported fields: name, cases, execution')
    import re
    ids=set()
    for case in suite['cases']:
        if not isinstance(case,dict) or set(case)-{'id','mode','input','expect'} or not re.fullmatch('[A-Za-z0-9_-]+',str(case.get('id',''))):raise InputError('Invalid test case')
        if case['id'] in ids:raise InputError('Duplicate test id')
        ids.add(case['id'])
        if case.get('mode') not in {'compile','reconstruction','offline_score'} or not isinstance(case.get('input'),dict):raise InputError('Unsupported test mode or input')
        allowed_input={'episode'} if case['mode']=='offline_score' else {'image','text','prompt','scene_spec','profile','rules','models','prompts','runtime','asset_catalog','max_attempts','render','scene_id','engine','assets'}
        if set(case['input'])-allowed_input:raise InputError('Unknown input field in test case')
        if case['mode']=='offline_score' and set(case['input'])!={'episode'}:raise InputError('offline_score requires episode')
        if case['mode']=='compile' and ('scene_spec' not in case['input'] or any(k in case['input'] for k in ('image','text','prompt','models'))):raise InputError('Invalid compile input')
        if case['mode']=='reconstruction' and ('scene_spec' in case['input'] or not any(case['input'].get(k) for k in ('image','text','prompt'))):raise InputError('Invalid reconstruction input')
        expect=case.get('expect')
        if not isinstance(expect,dict) or not expect or set(expect)-{'status','label','complete','error_code'} or ('error_code' in expect and len(expect)>1):raise InputError('Invalid expect assertion')
        allowed={'label','complete'} if case['mode']=='offline_score' else {'status'}
        if set(expect)-allowed-{'error_code'}:raise InputError('Assertion does not apply to this mode')
    execution=suite.get('execution',{})
    if not isinstance(execution,dict) or set(execution)-{'workers'}:
        raise InputError('Legacy suite execution supports workers only; use JSON v2 for resume')
    if 'workers' in execution and (type(execution['workers']) is not int or not 1<=execution['workers']<=32):
        raise InputError('execution.workers must be 1..32')
    workers=execution.get('workers',1) if workers is None else workers
    if type(workers) is not int or not 1<=workers<=32: raise InputError('workers must be 1..32')
    output=Path(output_dir).resolve()
    from .jobs import _batch_lock
    with _batch_lock(output):
        if output.exists() and (not output.is_dir() or any(output.iterdir())):raise InputError('Suite output must be empty')
        completed={}
        profiles=list_profiles()
        def persist():
            checks=[completed[case['id']] for case in suite['cases'] if case['id'] in completed]
            write_json(output/'report.json',{'ok':False,'complete':False,'checks':checks})
        persist()
        if workers==1:
            for case in suite['cases']:
                completed[case['id']]=_run_test_case(case,base,output,profiles)
                persist()
        else:
            with ProcessPoolExecutor(max_workers=min(workers,len(suite['cases'])),mp_context=multiprocessing.get_context('spawn')) as pool:
                def submit(pool,case):
                    return pool.submit(_run_test_case,case,base,output,profiles)
                for case,result in completed_jobs(pool,suite['cases'],submit,window=2*workers):
                    completed[case['id']]=result
                    persist()
        checks=[completed[case['id']] for case in suite['cases']]
        report=TestReport(all(c['status']=='passed' for c in checks),checks,any(c['actual'].get('simulation_executed',False) for c in checks))
        write_json(output/'report.json',{**report.to_dict(),'complete':True})
        return report
