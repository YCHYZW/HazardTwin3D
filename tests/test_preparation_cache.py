import json
import os
from pathlib import Path
import multiprocessing
from concurrent.futures import Future
import pytest
from hazardtwin3d.integrations.preparation import FileDigests
from hazardtwin3d.integrations.parallel import completed_jobs


def test_file_digest_deduplicates_and_invalidates(tmp_path,monkeypatch):
    from hazardtwin3d.integrations import preparation
    path=tmp_path/'asset';path.write_bytes(b'first')
    original=preparation.file_digest;calls=[]
    def count(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(preparation,'file_digest',count)
    import time
    time.sleep(2.1)  # Let filesystem timestamps settle before permitting memoization.
    cache=FileDigests();first=cache(path)
    assert cache(path)==first and len(calls)==1
    stamp=path.stat().st_mtime_ns
    path.write_bytes(b'other');os.utime(path,ns=(stamp,stamp))
    assert cache(path)!=first and len(calls)==2


def test_parallel_submission_is_bounded_and_propagates_failure():
    submitted=[]
    def submit(pool,job):
        submitted.append(job);future=Future();future.set_result(job*2);return future
    iterator=completed_jobs(None,range(100),submit,window=4)
    first=next(iterator)
    assert len(submitted)==4
    results=[first,*iterator]
    assert sorted(results)==[(i,i*2) for i in range(100)]
    def fail(pool,job):
        future=Future();future.set_exception(RuntimeError('worker failed'));return future
    with pytest.raises(RuntimeError,match='worker failed'):
        list(completed_jobs(None,[1,2],fail,window=2))


def _box(tmp_path):
    trimesh=pytest.importorskip('trimesh');pytest.importorskip('pxr.Usd')
    source=tmp_path/'box.stl'
    trimesh.creation.box(extents=[2,3,4]).export(source)
    return source


def test_mesh_cache_matches_converter_and_invalidates(tmp_path,monkeypatch):
    from hazardtwin3d.assets import mesh
    from hazardtwin3d.assets.mesh_cache import convert_cached
    source=_box(tmp_path);monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'cache'))
    original=mesh.convert_mesh;calls=[]
    def count(*args,**kwargs):
        calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(mesh,'convert_mesh',count)
    size=convert_cached(source,tmp_path/'first.usda')
    assert convert_cached(source,tmp_path/'second.usda')==size and len(calls)==1
    original(source,tmp_path/'uncached.usda')
    assert (tmp_path/'first.usda').read_bytes()==(tmp_path/'uncached.usda').read_bytes()
    (tmp_path/'first.usda').write_text('local edit')
    convert_cached(source,tmp_path/'third.usda')
    assert (tmp_path/'third.usda').read_bytes()==(tmp_path/'uncached.usda').read_bytes()
    cached=next((tmp_path/'cache').rglob('model.usda'));cached.write_text('damaged')
    convert_cached(source,tmp_path/'repaired.usda');assert len(calls)==2
    assert (tmp_path/'repaired.usda').read_bytes()==(tmp_path/'uncached.usda').read_bytes()
    assert convert_cached(source,tmp_path/'scaled.usda',meters_per_unit=.1)==pytest.approx([.2,.3,.4])
    assert len(calls)==3
    import trimesh
    trimesh.creation.box(extents=[5,6,7]).export(source)
    assert convert_cached(source,tmp_path/'changed.usda')==pytest.approx([5,6,7])
    assert len(calls)==4


@pytest.mark.parametrize('suffix,content',[('.gltf',json.dumps({'buffers':[{'uri':'external.bin'}]})),
                                         ('.ply','ply\nformat ascii 1.0\ncomment TextureFile texture.png\nend_header\n')])
def test_external_dependencies_bypass_cache(tmp_path,monkeypatch,suffix,content):
    from hazardtwin3d.assets import mesh
    from hazardtwin3d.assets.mesh_cache import convert_cached
    source=tmp_path/('scene'+suffix);source.write_text(content)
    calls=[]
    def fake(*args,**kwargs):calls.append(1);return [1,2,3]
    monkeypatch.setattr(mesh,'convert_mesh',fake)
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'cache'))
    convert_cached(source,tmp_path/'a.usda');convert_cached(source,tmp_path/'b.usda')
    assert len(calls)==2 and not (tmp_path/'cache').exists()


def test_disabled_or_unavailable_cache_falls_back(tmp_path,monkeypatch):
    from hazardtwin3d.assets.mesh_cache import convert_cached
    source=_box(tmp_path)
    unavailable=tmp_path/'not_a_directory';unavailable.write_text('file')
    monkeypatch.setenv('XDG_CACHE_HOME',str(unavailable))
    assert convert_cached(source,tmp_path/'fallback.usda')==pytest.approx([2,3,4])
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'cache'))
    monkeypatch.setenv('HAZARDTWIN_MESH_CACHE','0')
    assert convert_cached(source,tmp_path/'disabled.usda')==pytest.approx([2,3,4])
    assert not (tmp_path/'cache').exists()


def _cache_worker(source,destination,cache,calls,gate):
    os.environ['XDG_CACHE_HOME']=cache
    from hazardtwin3d.assets import mesh
    from hazardtwin3d.assets.mesh_cache import convert_cached
    original=mesh.convert_mesh
    def count(*args,**kwargs):
        with open(calls,'a') as stream:stream.write('convert\n')
        return original(*args,**kwargs)
    mesh.convert_mesh=count
    gate.wait(30)
    convert_cached(source,destination)


def test_concurrent_workers_convert_same_asset_once(tmp_path):
    source=_box(tmp_path);ctx=multiprocessing.get_context('spawn');gate=ctx.Event()
    workers=[ctx.Process(target=_cache_worker,args=(source,tmp_path/f'{i}.usda',str(tmp_path/'cache'),str(tmp_path/'calls'),gate)) for i in range(2)]
    try:
        for worker in workers:worker.start()
        gate.set()
        for worker in workers:
            worker.join(30);assert worker.exitcode==0
    finally:
        for worker in workers:
            if worker.is_alive():worker.terminate();worker.join()
    assert (tmp_path/'calls').read_text()=='convert\n'
    assert (tmp_path/'0.usda').read_bytes()==(tmp_path/'1.usda').read_bytes()
