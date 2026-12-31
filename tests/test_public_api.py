import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import pytest
from hazardtwin3d import (reconstruct,validate_scene,ModelConfig,EndpointConfig,PromptConfig,RuleIssue,
                         quick_test,list_profiles,register_profile,RuntimeConfig)
from hazardtwin3d.errors import InputError,RuleValidationError,RuleViolationError,RuntimeUnavailableError
from hazardtwin3d.rules import load_rules

@pytest.fixture
def spec():
    from importlib.resources import files
    return json.loads(files('hazardtwin3d').joinpath('resources/floor_and_counter.json').read_text())

@pytest.fixture
def models(monkeypatch):
    monkeypatch.setenv('TEST_MODEL_KEY','secret-not-for-artifacts')
    return ModelConfig(EndpointConfig('test-model','http://127.0.0.1:9/v1','TEST_MODEL_KEY'))


def test_install_import_is_light_and_has_no_environment_side_effects():
    code='''import os,sys
before=dict(os.environ)
import hazardtwin3d
assert dict(os.environ)==before
assert not {'torch','omnigibson','evaluation','digital_cousins','experiments'} & sys.modules.keys()
'''
    subprocess.run([sys.executable,'-c',code],check=True)


def test_compile_uses_final_categories_and_never_network(tmp_path,spec):
    rules={'schema_version':'1.0','constraints':[{'id':'counter','type':'object_count','selector':{'category':'counter'},'min':1,'max':1},
        {'id':'width','type':'size_range','selector':{'id':'counter_01'},'axis':'z','min_m':.1,'max_m':2}]}
    with patch('requests.sessions.Session.request',side_effect=AssertionError('Network is forbidden')):
        result=reconstruct(scene_spec=spec,rules=rules,output_dir=tmp_path/'out')
    assert result.ok and result.validation['runtime_validation']=='not_run'
    assert validate_scene(result,rules=rules)['status']=='passed'
    with pytest.raises(InputError):reconstruct(scene_spec=spec,output_dir=result.output_dir)


def test_text_without_image_cannot_silently_replace_original_engine(tmp_path,models):
    with patch('requests.post',side_effect=AssertionError('No request allowed')):
        with pytest.raises(InputError,match='requires an image'):
            reconstruct(text='A counter',prompt='Keep it blue',models=models,output_dir=tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_rules_fail_closed_and_report_failure(tmp_path,spec):
    rules={'schema_version':'1.0','constraints':[{'id':'missing','type':'size_range','selector':{'id':'absent'},'axis':'x','max_m':2}]}
    with pytest.raises(RuleViolationError):reconstruct(scene_spec=spec,rules=rules,output_dir=tmp_path/'out')
    assert json.loads((tmp_path/'out/validation.json').read_text())['error_code']=='RULE_VIOLATION'
    assert not (tmp_path/'out/resolved_scene.json').exists()


def test_runtime_rules_never_pass_without_measurements(tmp_path,spec):
    rules={'schema_version':'1.0','constraints':[{'id':'physics','type':'field_equals','phase':'runtime','path':'runtime_validation.runtime_validation','value':'passed'}]}
    result=reconstruct(scene_spec=spec,rules=rules,output_dir=tmp_path/'out')
    assert not result.ok and result.validation['status']=='pending_runtime'


def test_explicit_plugin_receives_immutable_context(tmp_path,spec):
    class MyRule:
        rule_id='my_rule';phase='resolved';version='1'
        def validate(self,context):
            with pytest.raises(TypeError):context.resolved['objects'][0]['position_m'][0]=100
            return [RuleIssue(self.rule_id,self.phase,'passed')]
    assert reconstruct(scene_spec=spec,rule_plugins=[MyRule()],output_dir=tmp_path/'out').ok

@pytest.mark.parametrize('invalid',[
 {'schema_version':'2.0','constraints':[]},
 {'schema_version':'1.0','constraints':[{'id':'x','type':'eval','expression':'1+1'}]},
 {'schema_version':'1.0','constraints':[{'id':'x','type':'object_count','selector':{'category':'floor'},'min':3,'max':1}]},
 {'schema_version':'1.0','constraints':[{'id':'x','type':'distance','subject':{'id':'a'},'reference':{'id':'b'},'max_m':float('nan')}]},
])
def test_invalid_rules_are_rejected(invalid):
    with pytest.raises(RuleValidationError):load_rules(invalid)


def test_image_generation_requires_runtime_before_spending_model_calls(tmp_path,models):
    from PIL import Image
    image=tmp_path/'input.png';Image.new('RGB',(8,8),'white').save(image)
    with patch('hazardtwin3d.runtime.doctor',return_value={'ok':False}), patch('requests.post',side_effect=AssertionError('No request allowed')):
        with pytest.raises(RuntimeUnavailableError):
            reconstruct(image=image,text='Keep the objects',models=models,output_dir=tmp_path/'out')


def test_six_profile_registry_and_custom_catalog(tmp_path,spec):
    profiles={p['name']:p for p in list_profiles()}
    assert {'fire','electrical','falling','water','hand','human','custom'}<=profiles.keys()
    p=register_profile('test_custom_room',prompt='Build a room')
    result=reconstruct(scene_spec=spec,profile=p.name,output_dir=tmp_path/'custom')
    assert result.profile==p.name


def test_bad_input_has_no_model_calls(tmp_path,models):
    with patch('requests.sessions.Session.request',side_effect=AssertionError('Unexpected network')):
        with pytest.raises(InputError):reconstruct(text=' ',models=models,output_dir=tmp_path/'out')
        with pytest.raises(InputError):reconstruct(image=tmp_path/'missing.png',models=models,output_dir=tmp_path/'out')


def test_offline_quick_test_and_truncated_trace(tmp_path):
    from hazardtwin3d import score_episode
    report=quick_test(output_dir=tmp_path/'quick')
    assert report.ok and not report.simulation_executed
    trace=tmp_path/'quick/safe/trajectory.jsonl'
    trace.write_text(trace.read_text().splitlines()[0]+'\n')
    with pytest.raises(InputError,match='incomplete'):score_episode(trace.parent)


def test_runtime_unavailable_is_explicit(tmp_path,spec):
    with pytest.raises(RuntimeUnavailableError):
        reconstruct(scene_spec=spec,render=True,runtime=RuntimeConfig(python='/missing/python'),output_dir=tmp_path/'out')


def test_image_generation_cannot_disable_original_render_audit(tmp_path,models):
    from PIL import Image
    image=tmp_path/'input.png';Image.new('RGB',(8,8),'white').save(image)
    with pytest.raises(InputError,match='requires rendering'):
        reconstruct(image=image,render=False,models=models,output_dir=tmp_path/'out')


def test_real_http_model_transport(tmp_path,spec,monkeypatch):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    import threading
    requests=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            response={'choices':[{'message':{'content':json.dumps(spec)},'finish_reason':'stop'}]}
            payload=json.dumps(response).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    monkeypatch.setenv('LOCAL_TEST_KEY','local-test')
    try:
        model=ModelConfig(EndpointConfig('fixture-model',f'http://127.0.0.1:{server.server_port}/v1','LOCAL_TEST_KEY'))
        assert model.generator.client().complete_json([{'role':'user','content':'Build a counter'}])==spec
        assert len(requests)==1 and requests[0]['model']=='fixture-model'
    finally:server.shutdown();server.server_close();thread.join()


def test_runtime_evidence_requires_same_scene_hash(tmp_path,spec):
    import hashlib
    result=reconstruct(scene_spec=spec,output_dir=tmp_path/'out')
    directory=result.output_dir/'render';directory.mkdir()
    (directory/'runtime_validation.json').write_text('{"runtime_validation":"passed"}')
    (directory/'source.sha256').write_text(hashlib.sha256(result.resolved_scene_path.read_bytes()).hexdigest())
    rules={'schema_version':'1.0','constraints':[{'id':'runtime','type':'field_equals','phase':'runtime','path':'runtime_validation.runtime_validation','value':'passed'}]}
    assert validate_scene(result,rules=rules)['status']=='passed'
    result.resolved_scene_path.write_text(result.resolved_scene_path.read_text()+' ')
    with pytest.raises(InputError,match='different scene'):validate_scene(result,rules=rules)
