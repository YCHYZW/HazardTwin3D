"""Simulator execution is isolated from lightweight reconstruction imports."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from .config import RuntimeConfig
from .errors import InputError, RuntimeUnavailableError, RuntimeValidationError


def runtime_environment(config=None):
    config=config or RuntimeConfig()
    cache=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'hazardtwin3d'
    result={'OMNIGIBSON_APPDATA_PATH':str(cache/'omnigibson_appdata'),
            'DIGITAL_COUSINS_RESOURCE_DIR':str(cache/'resources'),
            'FULL_MESH_VERIFY':'1' if config.full_mesh else '0','HAZARD_EFFECT_PREVIEW':'0',
            'OMNIGIBSON_HEADLESS':'True'}
    for key,value in [('OMNIGIBSON_DATA_PATH',config.behavior_assets),('SYNBODY_ASSETS_PATH',config.synbody_assets),('HAZARDARENA_ASSETS_PATH',config.hazardarena_assets)]:
        if value:result[key]=str(Path(value).expanduser().resolve())
    return result


def _python(config):
    value=config.python or os.environ.get('OMNIGIBSON_PYTHON') or sys.executable
    found=shutil.which(str(value))
    if not found:raise RuntimeUnavailableError(f'Simulator Python not found: {value}')
    return found


def doctor(*, runtime=None):
    from . import __version__
    config=runtime or RuntimeConfig();checks=[]
    try:
        python=_python(config)
        script='''import importlib.util, json
from importlib.metadata import version, PackageNotFoundError
try: package_version=version("hazardtwin3d")
except PackageNotFoundError: package_version=None
print(json.dumps({"version":package_version,"modules":{n:importlib.util.find_spec(n) is not None for n in ("hazardtwin3d","omnigibson","torch")}}))
'''
        completed=subprocess.run([python,'-c',script],capture_output=True,text=True,timeout=20)
        if completed.returncode:raise RuntimeUnavailableError('Simulator interpreter cannot inspect installed packages')
        info=json.loads(completed.stdout.strip().splitlines()[-1])
        for name,exists in info['modules'].items():checks.append({'name':name,'status':'passed' if exists else 'blocked'})
        checks.append({'name':'package_version','status':'passed' if info['version']==__version__ else 'blocked','expected':__version__,'actual':info['version']})
    except (RuntimeUnavailableError,OSError,ValueError,IndexError,subprocess.TimeoutExpired) as exc:
        python=str(config.python or sys.executable);checks.append({'name':'interpreter','status':'blocked','message':str(exc)})
    env={**os.environ,**runtime_environment(config)}
    behavior=env.get('OMNIGIBSON_DATA_PATH')
    valid=bool(behavior and (Path(behavior)/'omnigibson-robot-assets').is_dir() and (Path(behavior)/'omnigibson.key').is_file())
    checks.append({'name':'behavior_assets','status':'passed' if valid else 'blocked','path':behavior,
                   'message':'Requires omnigibson-robot-assets and omnigibson.key'})
    for key in ['SYNBODY_ASSETS_PATH','HAZARDARENA_ASSETS_PATH']:
        value=env.get(key)
        checks.append({'name':key,'status':'available' if value and Path(value).is_dir() else 'not_configured','path':value})
    return {'ok':not any(c['status']=='blocked' for c in checks),'python':python,'checks':checks,
            'gpu_execution_verified':False,'note':'Checks installed modules and asset roots, not driver compatibility or scene-specific assets.'}


def run_process(command, *, output_dir, timeout_s, env=None):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    with (output/'runtime.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=(os.name=='posix'))
        try:returncode=process.wait(timeout=timeout_s)
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            if os.name=='posix':os.killpg(process.pid,signal.SIGTERM)
            else:process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name=='posix':os.killpg(process.pid,signal.SIGKILL)
                else:process.kill()
                process.wait()
            raise
    if returncode:raise RuntimeValidationError(f'Runtime exited with code {returncode}; see {output / "runtime.log"}')


def render(scene, *, output_dir=None, runtime=None):
    config=runtime or RuntimeConfig()
    source=Path(getattr(scene,'resolved_scene_path',scene)).expanduser().resolve()
    if not source.is_file():raise InputError(f'Resolved scene not found: {source}')
    output=Path(output_dir).expanduser().resolve() if output_dir else source.parent/'render'
    if output.exists() and any(output.iterdir()):raise InputError(f'Render output directory is not empty: {output}')
    report=doctor(runtime=config)
    if not report['ok']:raise RuntimeUnavailableError('Runtime preflight failed; run hazardtwin3d doctor --runtime runtime.json')
    command=[_python(config),'-m','hazardtwin3d.reconstruction.runtime','--resolved-scene',str(source),'--output-dir',str(output)]
    try:run_process(command,output_dir=output,timeout_s=config.timeout_s,env={**os.environ,**runtime_environment(config)})
    except subprocess.TimeoutExpired as exc:raise RuntimeValidationError(f'Render timed out; see {output / "runtime.log"}') from exc
    try:validation=json.loads((output/'runtime_validation.json').read_text())
    except (OSError,ValueError) as exc:raise RuntimeValidationError('Runtime produced no valid validation report') from exc
    if validation.get('runtime_validation')!='passed':raise RuntimeValidationError(f'Runtime validation did not pass; see {output}')
    import hashlib
    (output/'source.sha256').write_text(hashlib.sha256(source.read_bytes()).hexdigest()+'\n')
    result={'runtime_validation':validation}
    for name in ('manipulation_validation','water_control_verification','hand_initial_evidence','human_initial_evidence'):
        path=output/(name+'.json')
        if path.is_file():result[name]=json.loads(path.read_text())
    if config.full_mesh and result.get('manipulation_validation',{}).get('status')!='passed':
        raise RuntimeValidationError('Full-mesh verification was requested but did not pass')
    return result
