import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from pathlib import Path
import threading
from unittest.mock import patch
import pytest
from hazardtwin3d import run_config, load_config, reconstruct, EndpointConfig
from hazardtwin3d.errors import InputError


def spec():
    return json.loads(files('hazardtwin3d').joinpath('resources/floor_and_counter.json').read_text())


def config():
    return {'schema_version':'2.0','scenes':[{'id':'example','input':{'scene_spec':spec()}}]}


def test_batch_failure_does_not_stop_later_scene(tmp_path):
    data=config()
    bad=copy.deepcopy(data['scenes'][0]);bad['id']='bad'
    bad['input']['rules']={'schema_version':'1.0','constraints':[{'id':'reject','type':'object_count','selector':{'category':'floor'},'min':3}]}
    data['scenes'].insert(0,bad)
    with patch('requests.post',side_effect=AssertionError('No model for specs')):
        report=run_config(data,output_dir=tmp_path/'out')
    assert not report.ok
    assert [c['status'] for c in report.checks]==['failed','passed']
    assert (tmp_path/'out/scenes/example/resolved_scene.json').is_file()
    assert json.loads((tmp_path/'out/report.json').read_text())['complete']


def test_defaults_override_selection_and_runtime_paths(tmp_path):
    data=config();data['defaults']={'prompts':{'planner':'shared'},'runtime':{'python':'./venv/bin/python','behavior_assets':'./data'}}
    data['scenes'][0]['input']['prompts']={'vision':'local'}
    _,cases=load_config(data,base_dir=tmp_path,scene_ids=['example'])
    assert cases[0]['input']['prompts'].planner=='' # whole field replacement
    assert cases[0]['input']['runtime'].behavior_assets==str(tmp_path/'data')
    with pytest.raises(InputError,match='unknown'):load_config(data,scene_ids=['missing'])


@pytest.mark.parametrize('mutation',[
    lambda c:c.update(extra=True),
    lambda c:c['scenes'].append(copy.deepcopy(c['scenes'][0])),
    lambda c:c['scenes'][0]['input'].update(text='conflicts with spec'),
    lambda c:c['scenes'][0]['input'].update(models={'planner':{'model':'x','api_key':'secret'}}),
])
def test_invalid_config_rejected_before_outputs(tmp_path,mutation):
    data=config();mutation(data)
    with pytest.raises(InputError):run_config(data,output_dir=tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_relative_custom_usd_and_manifest(tmp_path):
    assets=tmp_path/'project/assets';assets.mkdir(parents=True)
    (assets/'counter.usda').write_text('#usda 1.0\n(defaultPrim="Model"\nmetersPerUnit=1\nupAxis="Z")\ndef Xform "Model" {}\n')
    data=config();data['scenes'][0]['input']['scene_spec']['objects'][1].update(asset_ref='my_counter',size_m=[.6,.6,.9])
    data['defaults']={'assets':{'root':'./assets','entries':[{'id':'my_counter','path':'counter.usda','category':'counter','native_size_m':[1,1,1]}]}}
    path=tmp_path/'project/config.json';path.write_text(json.dumps(data))
    report=run_config(path,output_dir=tmp_path/'out');assert report.ok
    resolved=json.loads((tmp_path/'out/scenes/example/resolved_scene.json').read_text())
    obj=next(o for o in resolved['omnigibson_config']['objects'] if o['name']=='counter_01')
    assert obj['type']=='USDObject' and obj['usd_path']==str(assets/'counter.usda')
    assert obj['scale']==[.6,.6,.9]
    metadata=json.loads((tmp_path/'out/scenes/example/assets/my_counter/metadata.json').read_text())
    assert len(metadata['source_sha256'])==64
    assert report.simulation_executed is False


def test_missing_asset_is_preflight_error(tmp_path):
    data=config();data['defaults']={'assets':{'entries':[{'id':'custom','path':'missing.usd','category':'counter','native_size_m':[1,1,1]}]}}
    with pytest.raises(InputError,match='does not exist'):run_config(data,base_dir=tmp_path,output_dir=tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_remote_generator_local_auditor_and_no_auth(tmp_path,monkeypatch):
    from PIL import Image
    Image.new('RGB',(8,8),'white').save(tmp_path/'input.png')
    scene=spec();scene['scene_id']='image_case'
    observed={'schema_version':'1.0','scene_id':'image_case','objects':[
        {'id':'floor_01','category':'floor','bbox_norm_xyxy':[0,0,1,1]},
        {'id':'counter_01','category':'counter','bbox_norm_xyxy':[.2,.2,.8,.8]}],
        'relations':scene['relations'],'assumptions':[],'unresolved':[]}
    from test_dual_agent import audit
    monkeypatch.setattr('hazardtwin3d.runtime.doctor',lambda **kw:{'ok':True})
    def renderer(self,path,output):
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(8,8),'blue').save(output/'scene.png')
        (output/'runtime_validation.json').write_text('{"runtime_validation":"passed"}')
    monkeypatch.setattr('hazardtwin3d.reconstruction.single_agent.SubprocessRenderer.__call__',renderer)
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'cache'))
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path,self.headers.get('Authorization'),request))
            response={'observation':observed,'scene_spec':scene} if request['model']=='generator' else audit()
            payload=json.dumps({'choices':[{'message':{'content':json.dumps(response)},'finish_reason':'stop'}]}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    monkeypatch.setenv('VISION_KEY','dont-save-this-key')
    data={'schema_version':'2.0','defaults':{'models':{
        'generator':{'model':'generator','base_url':base+'/remote/v1','api_key_env':'VISION_KEY'},
        'auditor':{'model':'auditor','base_url':base+'/local/v1','api_key_env':None,'json_mode':True,'max_retries':0}},
        'prompts':{'generator':'Observe visible objects','auditor':'Respect requested colors'},'engine':{'generation_attempts':1}},
        'scenes':[{'id':'image_case','input':{'image':'input.png','text':'Keep the counter','prompt':'Blue counter'}}]}
    try:
        report=run_config(data,base_dir=tmp_path,output_dir=tmp_path/'out');assert report.ok
        assert [r[0] for r in seen]==['/remote/v1/chat/completions','/local/v1/chat/completions']
        assert seen[0][1]=='Bearer dont-save-this-key' and seen[1][1] is None
        assert seen[1][2]['response_format']=={'type':'json_object'}
        assert 'Blue counter' in json.dumps(seen[1][2]['messages'])
        assert any(c.get('type')=='image_url' for c in seen[0][2]['messages'][1]['content'])
        assert 'dont-save-this-key' not in ''.join(p.read_text() for p in (tmp_path/'out').rglob('*.json'))
    finally:server.shutdown();server.server_close();thread.join()


def test_mesh_conversion_to_usd(tmp_path):
    trimesh=pytest.importorskip('trimesh');pytest.importorskip('pxr.Usd')
    from pxr import Usd, UsdGeom
    mesh=trimesh.creation.box(extents=[2,3,4]);mesh.export(tmp_path/'box.obj')
    scene=spec();scene['objects'][1]['asset_ref']='my_mesh'
    result=reconstruct(scene_spec=scene,assets={'root':str(tmp_path),'entries':[{
        'id':'my_mesh','path':'box.obj','category':'counter','meters_per_unit':.1}]},output_dir=tmp_path/'out')
    assert result.ok
    path=tmp_path/'out/assets/my_mesh/model.usda';stage=Usd.Stage.Open(str(path))
    assert stage.GetDefaultPrim().GetName()=='Model'
    assert UsdGeom.GetStageMetersPerUnit(stage)==1
    metadata=json.loads((path.parent/'metadata.json').read_text())
    assert metadata['native_size_m']==pytest.approx([.2,.3,.4])


def test_explicit_asset_catalog_avoids_implicit_dataset_search(tmp_path):
    source=tmp_path/'shape.usda';source.write_text('#usda 1.0\ndef Xform "Model" {}\n')
    scene=spec()
    scene['objects'][0]['asset_ref']='my_floor';scene['objects'][1]['asset_ref']='my_counter'
    assets={'root':str(tmp_path),'include_builtin':False,'entries':[
        {'id':'my_floor','path':'shape.usda','category':'floor','native_size_m':[4,4,.1]},
        {'id':'my_counter','path':'shape.usda','category':'counter','native_size_m':[.6,.6,.9]}]}
    with patch('hazardtwin3d.reconstruction.asset_retrieval.inspect_hazardarena_assets',side_effect=AssertionError('No implicit dataset search')):
        result=reconstruct(scene_spec=scene,assets=assets,output_dir=tmp_path/'out')
    assert result.ok
    catalog=json.loads((tmp_path/'out/asset_catalog.json').read_text())
    assert {a['id'] for a in catalog['assets']}=={'my_floor','my_counter'}
    assert catalog['discover_external_assets'] is False


def test_parallel_batch_resume_and_tampered_artifact(tmp_path):
    data=config()
    other=copy.deepcopy(data['scenes'][0]);other['id']='second'
    data['scenes'].append(other)
    data['execution']={'workers':2,'resume':True}
    output=tmp_path/'out'
    first=run_config(data,output_dir=output)
    assert first.ok and len(first.checks)==2
    second=run_config(data,output_dir=output)
    assert second.ok and all(c['skipped'] for c in second.checks)
    (output/'scenes/example/resolved_scene.json').unlink()
    third=run_config(data,output_dir=output)
    assert third.ok and not third.checks[0].get('skipped') and third.checks[1]['skipped']
    assert list((output/'attempts/example').iterdir())
    changed=copy.deepcopy(data);changed['scenes'][0]['input']['scene_spec']['objects'][1]['size_m']=[1,1,1]
    with pytest.raises(InputError,match='input changed'):
        run_config(changed,output_dir=output)


def test_resume_retries_failure_and_keeps_completed(tmp_path,monkeypatch):
    from hazardtwin3d import jobs
    data=config();second=copy.deepcopy(data['scenes'][0]);second['id']='second';data['scenes'].append(second)
    original=jobs.reconstruct
    calls=[]
    def flaky(**kwargs):
        calls.append(Path(kwargs['output_dir']).name)
        if calls==['example']: raise InputError('Transient fixture failure')
        return original(**kwargs)
    monkeypatch.setattr(jobs,'reconstruct',flaky)
    first=run_config(data,output_dir=tmp_path/'out')
    assert not first.ok
    again=run_config(data,output_dir=tmp_path/'out',resume=True)
    assert again.ok and calls==['example','second','example']
    assert again.checks[1]['skipped']


def test_parallel_registered_profile_survives_spawn(tmp_path,monkeypatch):
    from hazardtwin3d import register_profile, profiles
    monkeypatch.setattr(profiles,'_PROFILES',dict(profiles._PROFILES))
    register_profile('parallel_custom',prompt='Profile preserved in spawned worker')
    data=config();data['defaults']={'profile':'parallel_custom'}
    report=run_config(data,output_dir=tmp_path/'out',workers=2)
    assert report.ok
    saved=json.loads((tmp_path/'out/scenes/example/request.json').read_text())
    assert saved['profile']=='parallel_custom'
