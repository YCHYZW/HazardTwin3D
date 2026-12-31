"""Exercise the real restored scheduler with fixture models and renderer, not a mock engine."""
import copy
import hashlib
import json
from importlib.resources import files
from pathlib import Path
import pytest
from PIL import Image
from hazardtwin3d import reconstruct, ModelConfig, EndpointConfig, EngineConfig
from hazardtwin3d.errors import InputError, AuditRejectedError, AgentEngineError
from hazardtwin3d.reconstruction.audit import AUDIT_CHECKS
from hazardtwin3d.reconstruction.multi_agent import MultiSceneAgents


def candidate(scene_id='reference'):
    spec=json.loads(files('hazardtwin3d').joinpath('resources/floor_and_counter.json').read_text());spec['scene_id']=scene_id
    observation={'schema_version':'1.0','scene_id':scene_id,'objects':[
        {'id':'floor_01','category':'floor','bbox_norm_xyxy':[0,0,1,1]},
        {'id':'counter_01','category':'counter','bbox_norm_xyxy':[.2,.2,.8,.8]}],
        'relations':spec['relations'],'assumptions':[],'unresolved':[]}
    return {'observation':observation,'scene_spec':spec}


def audit(failed=False,review=False):
    report={'needs_revision':failed,'checks':{name:{'passed':not(failed and name=='visual_quality'),'evidence':'Fixture reference/render and runtime evidence'} for name in AUDIT_CHECKS},'issues':[]}
    if failed:report['issues']=[{'type':'placement','objects':['counter_01'],'severity':'P1','route':'generator','evidence':'Counter is too tall in the render','correction':'Set counter size_m z to 0.5'}]
    if review:report['issue_reviews']=[{'id':'F001','status':'resolved','evidence':'Updated render and dimensions show height 0.5'}]
    return report


class FakeClient:
    def __init__(self,model,responses,events):
        self.model=model;self.responses=list(responses);self.events=events;self.messages=[]
        self.url=f'https://{model}.example/v1/chat/completions';self.timeout_s=120;self.max_retries=1
    def complete_json(self,messages,max_tokens):
        self.events.append(self.model);self.messages.append(copy.deepcopy(messages))
        assert self.responses, f'Unexpected extra {self.model} call'
        item=self.responses.pop(0)
        if isinstance(item,BaseException):raise item
        return copy.deepcopy(item)


@pytest.fixture
def harness(tmp_path,monkeypatch):
    image=tmp_path/'reference.png';Image.new('RGB',(16,16),'white').save(image)
    events=[];renders=[]
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'cache'))
    monkeypatch.setattr('hazardtwin3d.runtime.doctor',lambda **kw:{'ok':True})
    def render(self,resolved_path,output_dir):
        events.append('render');renders.append(json.loads(Path(resolved_path).read_text()))
        output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(16,16),'blue').save(output_dir/'scene.png')
        (output_dir/'runtime_validation.json').write_text(json.dumps({'runtime_validation':'passed','render':str(output_dir/'scene.png'),'fixture':True}))
    monkeypatch.setattr('hazardtwin3d.reconstruction.single_agent.SubprocessRenderer.__call__',render)
    def configure(generations,audits):
        clients={'generator':FakeClient('generator',generations,events),'auditor':FakeClient('auditor',audits,events)}
        monkeypatch.setattr(EndpointConfig,'client',lambda self:clients[self.model])
        return clients
    return image,events,renders,configure


def models():return ModelConfig(EndpointConfig('generator',api_key_env=None),EndpointConfig('auditor',api_key_env=None))


def test_original_engine_generates_renders_audits_and_patches(tmp_path,harness):
    image,events,renders,configure=harness
    clients=configure([candidate(),{'patch':{'objects':{'counter_01':{'size_m':[.6,.6,.5]}}}}],[audit(True),audit(review=True)])
    result=reconstruct(image=image,text='Keep the two objects',prompt='Preserve the floor',models=models(),
        engine=EngineConfig(max_revisions=1,generation_attempts=1),output_dir=tmp_path/'out')
    assert result.ok and events==['generator','render','auditor','generator','render','auditor']
    assert result.validation['independent_audit']=='accepted'
    assert json.loads((result.output_dir/'validation.json').read_text())['status']=='accepted' # original artifact intact
    assert (result.output_dir/'checkpoint.json').exists()
    assert (result.output_dir/'token_usage.json').exists()
    assert list(result.output_dir.rglob('local_patch_1.json'))
    assert json.loads((result.output_dir/'scene_memory.json').read_text())['issues'][0]['status']=='resolved'
    assert 'Preserve the floor' in json.dumps(clients['generator'].messages[1])
    assert 'Preserve the floor' in json.dumps(clients['auditor'].messages[0])
    assert 'independent auditor' in clients['auditor'].messages[0][0]['content']
    images=[part for message in clients['auditor'].messages[0] if isinstance(message['content'],list) for part in message['content'] if part.get('type')=='image_url']
    assert len(images)==2
    assert next(o for o in renders[-1]['objects'] if o['id']=='counter_01')['size_m'][2]==.5


def test_revision_limit_is_not_success(tmp_path,harness):
    image,events,_,configure=harness;configure([candidate()],[audit(True)])
    with pytest.raises(AuditRejectedError):
        reconstruct(image=image,models=models(),engine={'max_revisions':0,'generation_attempts':1},output_dir=tmp_path/'out')
    manifest=json.loads((tmp_path/'out/multi_manifest.json').read_text())
    assert manifest['status']=='revision_limit'
    assert not (tmp_path/'out/package.validation.json').exists()


def test_original_failure_auditor_retries_tool_without_regeneration(tmp_path,harness,monkeypatch):
    image,events,_,configure=harness
    configure([candidate()],[{'action':'retry','diagnosis':'Temporary simulator failure','issues':['Retry the renderer with unchanged scene']},audit(review=True)])
    from hazardtwin3d.reconstruction.single_agent import SubprocessRenderer
    normal=SubprocessRenderer.__call__;calls=[]
    def fail_first(self,path,out):
        calls.append(1)
        if len(calls)==1:
            events.append('render_failed');Path(out).mkdir(parents=True)
            (Path(out)/'runtime_validation.json').write_text('{"runtime_validation":"failed","error":"temporary"}')
            raise RuntimeError('temporary simulator failure')
        return normal(self,path,out)
    monkeypatch.setattr(SubprocessRenderer,'__call__',fail_first)
    result=reconstruct(image=image,models=models(),engine={'max_revisions':1,'generation_attempts':1},output_dir=tmp_path/'out')
    assert result.ok and events==['generator','render_failed','auditor','render','auditor']
    assert list(result.output_dir.rglob('failure_audit.json'))


def test_rules_enter_original_failure_feedback_loop(tmp_path,harness):
    image,events,_,configure=harness
    configure([candidate(),{'patch':{'objects':{'counter_01':{'size_m':[.6,.6,.5]}}}}],
              [{'action':'regenerate','diagnosis':'Counter height violates explicit rule','issues':['Set counter height to 0.5']},audit(review=True)])
    rules={'schema_version':'1.0','constraints':[{'id':'short','type':'size_range','selector':{'category':'counter'},'axis':'z','max_m':.6}]}
    # Initial built-in counter is .9 high. Rule failure occurs before rendering.
    result=reconstruct(image=image,models=models(),rules=rules,engine={'max_revisions':1,'generation_attempts':1},output_dir=tmp_path/'out')
    assert result.ok and events==['generator','auditor','generator','render','auditor']
    assert json.loads((result.output_dir/'rules.report.json').read_text())['status']=='passed'


def test_no_missing_render_or_budget_bypass(tmp_path,harness,monkeypatch):
    image,events,_,configure=harness;configure([candidate()],[])
    with pytest.raises(AgentEngineError):
        reconstruct(image=image,models=models(),engine={'max_model_calls':1,'generation_attempts':1},output_dir=tmp_path/'out')
    assert events==['generator','render']
    assert json.loads((tmp_path/'out/checkpoint.json').read_text())['status']=='budget_exhausted'


def test_resume_uses_original_checkpoint_without_new_calls(tmp_path,harness):
    image,events,_,configure=harness;configure([candidate()],[audit()])
    result=reconstruct(image=image,models=models(),engine={'generation_attempts':1},output_dir=tmp_path/'out')
    events.clear()
    again=reconstruct(image=image,models=models(),engine={'generation_attempts':1},output_dir=tmp_path/'out')
    assert again.ok and events==[]
    with pytest.raises(InputError,match='resume inputs changed'):
        reconstruct(image=image,prompt='changed',models=models(),output_dir=tmp_path/'out')


def test_source_engine_files_are_only_namespace_relocations():
    root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'engine_source_manifest.json').read_text())
    import hazardtwin3d
    installed=Path(hazardtwin3d.__file__).parent
    for entry in manifest['files']:
        path=installed/Path(entry['destination']).relative_to('src/hazardtwin3d')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['relocated_sha256'],entry['destination']
        original=path.read_text()
        for before,after in reversed(manifest['translations']):original=original.replace(after,before)
        assert hashlib.sha256(original.encode()).hexdigest()==entry['source_sha256'],entry['source']
    from hazardtwin3d.integrations.dual_agent import ConfiguredAgents
    import inspect
    options=EngineConfig()
    for name in ('max_revisions','generation_attempts','max_model_calls','max_seconds','resume'):
        assert getattr(options,name)==inspect.signature(MultiSceneAgents._run).parameters[name].default
    assert ConfiguredAgents.run is MultiSceneAgents.run
    assert ConfiguredAgents._run is MultiSceneAgents._run
    assert ConfiguredAgents._generate is MultiSceneAgents._generate
    assert ConfiguredAgents._audit is MultiSceneAgents._audit


def test_missing_actual_render_cannot_be_approved(tmp_path,harness,monkeypatch):
    image,events,_,configure=harness;configure([candidate()],[audit()])
    def no_image(self,path,output):
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        (output/'runtime_validation.json').write_text('{"runtime_validation":"passed"}')
    monkeypatch.setattr('hazardtwin3d.reconstruction.single_agent.SubprocessRenderer.__call__',no_image)
    with pytest.raises(AgentEngineError):
        reconstruct(image=image,models=models(),engine={'max_revisions':0,'generation_attempts':1},output_dir=tmp_path/'out')
    assert events==['generator']
    assert json.loads((tmp_path/'out/checkpoint.json').read_text())['status']=='failed'


def test_audit_cannot_forget_unresolved_historical_issue(tmp_path,harness):
    image,_,_,configure=harness
    configure([candidate(),{'patch':{'objects':{'counter_01':{'size_m':[.6,.6,.5]}}}}],[audit(True),audit()])
    with pytest.raises(AgentEngineError):
        reconstruct(image=image,models=models(),engine={'max_revisions':1,'generation_attempts':1},output_dir=tmp_path/'out')
    assert json.loads((tmp_path/'out/checkpoint.json').read_text())['status']!='accepted'


def test_framework_block_is_preserved(tmp_path,harness):
    image,_,_,configure=harness;report=audit(True)
    report['issues'][0].update(type='missing_capability',route='framework',evidence='Missing simulator capability',correction='Implement the missing capability')
    configure([candidate()],[report])
    with pytest.raises(AgentEngineError):
        reconstruct(image=image,models=models(),engine={'generation_attempts':1},output_dir=tmp_path/'out')
    assert json.loads((tmp_path/'out/checkpoint.json').read_text())['status']=='blocked_framework'


def test_role_prompts_remain_isolated_across_revisions_and_resume(tmp_path,harness):
    from hazardtwin3d import PromptConfig
    image,events,_,configure=harness
    clients=configure([candidate(),{'patch':{'objects':{'counter_01':{'size_m':[.6,.6,.5]}}}}],
                      [audit(True),audit(review=True)])
    prompts=PromptConfig(generator='GENERATOR_ONLY_MARKER',auditor='AUDITOR_ONLY_MARKER')
    result=reconstruct(image=image,models=models(),prompts=prompts,
        engine={'max_revisions':1,'generation_attempts':1},output_dir=tmp_path/'out')
    assert result.ok
    for role,other in [('generator','auditor'),('auditor','generator')]:
        assert len(clients[role].messages)==2
        for messages in clients[role].messages:
            assert role.upper()+'_ONLY_MARKER' in json.dumps(messages)
            assert other.upper()+'_ONLY_MARKER' not in json.dumps(messages)
            assert '_ONLY_MARKER' not in json.dumps([m for m in messages if m['role']=='system'])
    with pytest.raises(InputError):
        reconstruct(image=image,models=models(),prompts=PromptConfig(generator='changed'),output_dir=tmp_path/'out')


def test_registered_profile_prompt_reaches_both_agents(tmp_path,harness,monkeypatch):
    from hazardtwin3d import register_profile
    from hazardtwin3d import profiles
    monkeypatch.setattr(profiles,'_PROFILES',dict(profiles._PROFILES))
    register_profile('my_custom_room',prompt='PROFILE_REQUIREMENT_MARKER')
    image,events,_,configure=harness
    clients=configure([candidate()],[audit()])
    result=reconstruct(image=image,models=models(),profile='my_custom_room',text='SCENE_TEXT_MARKER',
                       engine={'generation_attempts':1},output_dir=tmp_path/'out')
    assert result.ok
    for client in clients.values():
        assert 'PROFILE_REQUIREMENT_MARKER' in json.dumps(client.messages)
        assert 'SCENE_TEXT_MARKER' in json.dumps(client.messages)
    request=json.loads((tmp_path/'out/request.json').read_text())
    assert request['profile_prompt']=='PROFILE_REQUIREMENT_MARKER'


def test_reaudit_existing_uses_original_auditor_before_generator(tmp_path,harness):
    image,events,_,configure=harness
    configure([candidate()],[audit()])
    reconstruct(image=image,models=models(),engine={'generation_attempts':1},output_dir=tmp_path/'out')
    events.clear()
    configure([],[audit()])
    result=reconstruct(image=image,models=models(),engine={'generation_attempts':1,'reaudit_existing':True},output_dir=tmp_path/'out')
    assert result.ok
    assert events==['auditor']
    assert list((tmp_path/'out/incompatible_runs').iterdir())


def test_engine_reaudit_requires_resume():
    with pytest.raises(InputError,match='requires'):
        EngineConfig(resume=False,reaudit_existing=True)


def test_reaudit_can_adopt_original_scene_without_package_request(tmp_path,harness):
    image,events,_,configure=harness
    configure([candidate()],[audit()])
    reconstruct(image=image,models=models(),engine={'generation_attempts':1},output_dir=tmp_path/'out')
    (tmp_path/'out/request.json').unlink()
    events.clear();configure([],[audit()])
    result=reconstruct(image=image,models=models(),engine={'generation_attempts':1,'reaudit_existing':True},output_dir=tmp_path/'out')
    assert result.ok and events==['auditor']


def test_batch_resume_after_missing_completion_record_then_reaudit(tmp_path,harness):
    from hazardtwin3d import run_config
    image,events,_,configure=harness
    configure([candidate()],[audit()])
    data={'schema_version':'2.0','defaults':{'models':models().to_dict(),'engine':{'generation_attempts':1}},
          'scenes':[{'id':'reference','input':{'image':str(image)}}]}
    assert run_config(data,output_dir=tmp_path/'batch').ok
    (tmp_path/'batch/scenes/reference/case.state.json').unlink()
    events.clear();configure([],[])
    assert run_config(data,output_dir=tmp_path/'batch',resume=True).ok
    assert events==[]
    configure([],[audit()])
    assert run_config(data,output_dir=tmp_path/'batch',resume=True,reaudit_existing=True).ok
    assert events==['auditor']


def test_batch_legacy_attempts_alias_with_resume(tmp_path,harness):
    from hazardtwin3d import run_config
    image,events,_,configure=harness;configure([candidate()],[audit()])
    data={'schema_version':'2.0','defaults':{'models':models().to_dict(),'max_attempts':1},
          'scenes':[{'id':'reference','input':{'image':str(image)}}]}
    assert run_config(data,output_dir=tmp_path/'batch',resume=True).ok
    assert events==['generator','render','auditor']
