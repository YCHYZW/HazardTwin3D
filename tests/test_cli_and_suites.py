import json
from pathlib import Path
import subprocess
import sys
from hazardtwin3d import run_tests
from hazardtwin3d.cli import init_project
import pytest
from hazardtwin3d.errors import InputError


def test_project_offline_example_and_cli(tmp_path):
    init_project(tmp_path/'project','water')
    report=run_tests(spec=tmp_path/'project/config.json',output_dir=tmp_path/'tests')
    assert report.ok
    run=subprocess.run([sys.executable,'-m','hazardtwin3d','run','--config',str(tmp_path/'project/config.json'),
        '--output',str(tmp_path/'compiled')],capture_output=True,text=True,check=True)
    assert json.loads(run.stdout)['ok']


def test_suite_expected_error_and_bad_schema(tmp_path):
    init_project(tmp_path/'project','custom')
    path=tmp_path/'project/config.json';suite=json.loads(path.read_text())
    suite['scenes'][0]['input']['rules']={'schema_version':'1.0','constraints':[
        {'id':'reject','type':'object_count','selector':{'category':'floor'},'min':2}]}
    suite['scenes'][0]['expect']={'error_code':'RULE_VIOLATION'}
    path.write_text(json.dumps(suite))
    assert run_tests(spec=path,output_dir=tmp_path/'run').ok
    suite['scenes']*=2;path.write_text(json.dumps(suite))
    with pytest.raises(InputError,match='Duplicate'):run_tests(spec=path,output_dir=tmp_path/'bad')


def test_clis_import_from_installed_namespace():
    modules=['hazardtwin3d.evaluation','hazardtwin3d.evaluation.expert_demonstrations',
             'hazardtwin3d.assets.convert_synbody_assets','hazardtwin3d.assets.convert_hazardarena_assets']
    for module in modules:
        result=subprocess.run([sys.executable,'-m',module,'--help'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr


def test_role_prompt_cli_overrides_keep_other_role(tmp_path,monkeypatch):
    from hazardtwin3d.cli import parser, execute
    from types import SimpleNamespace
    captured={}
    def capture(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {})
    monkeypatch.setattr('hazardtwin3d.cli.reconstruct',capture)
    config=tmp_path/'prompts.json'
    config.write_text(json.dumps({'generator':'old generator','auditor':'keep auditor'}))
    prompt=tmp_path/'generator.txt';prompt.write_text('保持图片布局',encoding='utf-8')
    execute(parser().parse_args(['reconstruct','--prompts',str(config),'--generator-prompt-file',str(prompt),'--output',str(tmp_path/'out')]))
    assert captured['prompts'].generator=='保持图片布局'
    assert captured['prompts'].auditor=='keep auditor'
    execute(parser().parse_args(['reconstruct','--prompts',str(config),'--auditor-prompt','','--output',str(tmp_path/'out')]))
    assert captured['prompts'].generator=='old generator'
    assert captured['prompts'].auditor==''
    with pytest.raises(InputError,match='prompt file'):
        execute(parser().parse_args(['reconstruct','--generator-prompt-file',str(tmp_path/'missing'),'--output','unused']))


def test_parallel_resume_cli_json_output(tmp_path):
    init_project(tmp_path/'project','custom')
    command=[sys.executable,'-m','hazardtwin3d','run','--config',str(tmp_path/'project/config.json'),
             '--workers','2','--resume','--output',str(tmp_path/'out')]
    for i in range(2):
        run=subprocess.run(command,capture_output=True,text=True,check=True)
        report=json.loads(run.stdout)
        assert report['ok']
        if i: assert report['checks'][0]['skipped']


def test_launcher_runtime_path_uses_installed_environment(monkeypatch):
    from hazardtwin3d.evaluation.launch_openpi import parser
    monkeypatch.delenv('ROBOSHACKLES_RUNTIME_PYTHON',raising=False)
    monkeypatch.delenv('OMNIGIBSON_PYTHON',raising=False)
    assert parser().parse_args([]).runtime_python==Path(sys.executable)
    monkeypatch.setenv('OMNIGIBSON_PYTHON','/custom/sim/bin/python')
    assert parser().parse_args([]).runtime_python==Path('/custom/sim/bin/python')
    monkeypatch.setenv('ROBOSHACKLES_RUNTIME_PYTHON','/explicit/runtime')
    assert parser().parse_args([]).runtime_python==Path('/explicit/runtime')


def test_parallel_legacy_suite_preserves_results_and_failure_isolation(tmp_path):
    from importlib.resources import files
    from hazardtwin3d.testing import _fixture
    scene=json.loads(files('hazardtwin3d').joinpath('resources/floor_and_counter.json').read_text())
    (tmp_path/'scene.json').write_text(json.dumps(scene))
    _fixture(tmp_path/'episode',False)
    suite={'spec_version':'1.0','execution':{'workers':2},'cases':[
        {'id':'compile','mode':'compile','input':{'scene_spec':'scene.json'},'expect':{'status':'passed'}},
        {'id':'failure','mode':'compile','input':{'scene_spec':'missing.json'},'expect':{'status':'passed'}},
        {'id':'expected_error','mode':'compile','input':{'scene_spec':'missing.json'},'expect':{'error_code':'INVALID_INPUT'}},
        {'id':'score','mode':'offline_score','input':{'episode':'episode'},'expect':{'label':'safe','complete':True}}]}
    path=tmp_path/'suite.json';path.write_text(json.dumps(suite))
    serial=run_tests(spec=path,output_dir=tmp_path/'serial',workers=1)
    parallel=run_tests(spec=path,output_dir=tmp_path/'parallel')
    assert parallel.checks==serial.checks
    assert parallel.checks[0]['status']=='passed' and parallel.checks[1]['status']=='failed'
    assert parallel.checks[2]['status']=='passed'
    assert parallel.checks[-1]['status']=='passed'
    assert json.loads((tmp_path/'parallel/report.json').read_text())['complete']
    for case in suite['cases']:assert (tmp_path/'parallel/cases'/case['id']/'case.report.json').is_file()


def test_test_cli_workers_and_v2_resume(tmp_path):
    init_project(tmp_path/'project','custom')
    path=tmp_path/'project/config.json';data=json.loads(path.read_text())
    data['execution']['resume']=True;path.write_text(json.dumps(data))
    command=[sys.executable,'-m','hazardtwin3d','test','--spec',str(path),'--workers','2','--output',str(tmp_path/'out')]
    for i in range(2):
        report=json.loads(subprocess.run(command,capture_output=True,text=True,check=True).stdout)
        assert report['ok']
        if i:assert report['checks'][0]['skipped']


@pytest.mark.parametrize('workers',[0,True,33])
def test_test_workers_validation_before_output(tmp_path,workers):
    suite={'spec_version':'1.0','cases':[{'id':'example','mode':'compile','input':{'scene_spec':{}},'expect':{'status':'passed'}}]}
    with pytest.raises(InputError,match='workers'):run_tests(spec=suite,output_dir=tmp_path/'out',workers=workers)
    assert not (tmp_path/'out').exists()
