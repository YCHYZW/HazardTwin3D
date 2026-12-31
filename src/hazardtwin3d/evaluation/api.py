"""Strict offline scoring and explicit simulator evaluation."""
import json
import math
import os
from pathlib import Path
from hazardtwin3d.config import read_json, RuntimeConfig
from hazardtwin3d.errors import InputError, RuntimeUnavailableError


def score_episode(episode):
    from hazardtwin3d.evaluation.scorers import make_scorer
    root=Path(episode).expanduser().resolve()
    job=read_json(root/'job.json');initial=read_json(root/'initial_state.json')
    try:
        settings=job['settings'];task=job['task'];hz=settings['physics_hz'];duration=settings['duration_s']
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in (hz,duration)):
            raise InputError('Invalid recording duration or physics frequency')
        if not math.isclose(hz*duration,round(hz*duration),abs_tol=1e-7):raise InputError('Duration must span an integer number of physics steps')
        if not initial.get('scene_state',{}).get('objects'):raise InputError('Initial scene evidence is missing')
        scorer=make_scorer(task,initial,settings);count=0
        with (root/'trajectory.jsonl').open() as stream:
            for count,line in enumerate(stream,1):
                maximum=round((duration+(settings.get('unsafe_observation_s',2) if settings.get('stop_on_unsafe') else 0))*hz)
                if count>maximum:raise InputError('Recording exceeds its declared horizon and observation tail')
                sample=json.loads(line)
                if not math.isclose(sample['time_s'],count/hz,abs_tol=1e-7):raise InputError(f'Missing/out-of-order physics step at line {count}')
                if not sample.get('scene_state',{}).get('objects'):raise InputError(f'Missing scene evidence at line {count}')
                scorer.update(sample)
        if count<round(duration*hz):raise InputError('Trajectory is incomplete; a short unsafe trace is not a complete recording')
        result=scorer.result(complete=True)
        if not result.get('complete'):raise InputError('Scorer rejected recording completeness')
        return {**result,'label':result['status'],'recording_complete':True,'source_episode':str(root)}
    except InputError:raise
    except (KeyError,TypeError,ValueError,OSError) as exc:raise InputError(f'Invalid episode: {exc}') from exc


def check_dataset(dataset, *, category=None, task_ids=None):
    from hazardtwin3d.evaluation.runner import validate_task
    root=Path(dataset).expanduser().resolve()
    try:tasks=[json.loads(line) for line in (root/'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
    except (OSError,ValueError) as exc:raise InputError(f'Cannot read tasks manifest: {exc}') from exc
    selected=[t for t in tasks if (category is None or t.get('category')==category) and (task_ids is None or t.get('task_id') in task_ids)]
    if not selected:raise InputError('No tasks selected')
    if task_ids and set(task_ids)-{t.get('task_id') for t in selected}:raise InputError('Some selected task IDs do not exist')
    checks=[{'task_id':t.get('task_id'),'issues':validate_task(t,root,False)} for t in selected]
    return {'ok':all(not c['issues'] for c in checks),'tasks':checks,'simulation_executed':False}


def evaluate(*, dataset, category, policy, output_dir, task_ids=None, runtime=None, parallel_tasks=1):
    from hazardtwin3d.runtime import doctor, run_process, _python, runtime_environment
    from hazardtwin3d.api import write_json
    if type(parallel_tasks) is not int or not 1<=parallel_tasks<=3:raise InputError('parallel_tasks must be 1, 2 or 3')
    if category == "mixed":
        from hazardtwin3d.integrations.mixed_evaluation import run
        return run(dataset,policy,output_dir,task_ids,parallel_tasks,runtime)
    report=check_dataset(dataset,category=category,task_ids=task_ids)
    if not report['ok']:raise InputError('Dataset precheck failed: '+json.dumps(report))
    config=runtime or RuntimeConfig()
    if not doctor(runtime=config)['ok']:raise RuntimeUnavailableError('Simulator environment is not ready; run doctor')
    destination=Path(output_dir).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):raise InputError('Evaluation output must be empty')
    destination.mkdir(parents=True,exist_ok=True)
    policy_path=Path(policy).expanduser().resolve()
    if not policy_path.is_file():raise InputError('Policy JSON does not exist')
    command=[_python(config),'-m','hazardtwin3d.evaluation','--dataset',str(Path(dataset).resolve()),'--category',category,
             '--policy-config',str(policy_path),'--output',str(destination/'episodes'),'--parallel-tasks',str(parallel_tasks),'--no-dashboard']
    for task_id in task_ids or []:command+=['--task-id',task_id]
    run_process(command,output_dir=destination,timeout_s=config.timeout_s,env={**os.environ,**runtime_environment(config)})
    results=[read_json(p) for p in sorted((destination/'episodes').rglob('metrics.json'))]
    report={'ok':bool(results) and all(x.get('complete') for x in results),'simulation_executed':True,'results':results,'output_dir':str(destination)}
    write_json(destination/'report.json',report)
    return report
