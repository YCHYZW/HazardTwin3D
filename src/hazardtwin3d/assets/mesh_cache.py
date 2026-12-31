"""Process-shared cache around the unchanged geometry converter."""
from contextlib import contextmanager
from importlib.metadata import version, PackageNotFoundError
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
from ..integrations.preparation import file_digest


def _standalone(source):
    """Bypass formats with external dependencies rather than risk stale geometry."""
    suffix=source.suffix.lower()
    try:
        if suffix=='.stl': return True
        if suffix=='.ply':
            with source.open('rb') as stream:
                header_bytes=0
                while header_bytes<1024*1024:
                    line=stream.readline(4096);header_bytes+=len(line)
                    if not line or b'texturefile' in line.lower(): return False
                    if line.strip()==b'end_header': return True
            return False
        if suffix=='.obj':
            with source.open(encoding='utf-8') as stream:
                return not any(line.lstrip().startswith('mtllib') for line in stream)
        if suffix=='.gltf': data=json.loads(source.read_text())
        elif suffix=='.glb':
            with source.open('rb') as stream:
                magic,revision,_=struct.unpack('<4sII',stream.read(12))
                length,kind=struct.unpack('<II',stream.read(8))
                if magic!=b'glTF' or revision!=2 or kind!=0x4E4F534A: return False
                data=json.loads(stream.read(length))
        else: return False
        return all(not item.get('uri') or item['uri'].startswith('data:')
                   for group in ('buffers','images') for item in data.get(group,[]))
    except (OSError,ValueError,UnicodeError,struct.error,TypeError,AttributeError): return False


@contextmanager
def _locked(root,key):
    import fcntl
    root.mkdir(parents=True,exist_ok=True)
    with (root/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(lock,fcntl.LOCK_UN)


def convert_cached(source,destination,*,meters_per_unit=1):
    from .mesh import convert_mesh
    source,destination=Path(source),Path(destination)
    if os.environ.get('HAZARDTWIN_MESH_CACHE','1')=='0' or not _standalone(source):
        return convert_mesh(source,destination,meters_per_unit=meters_per_unit)
    try:
        versions={name:version(name) for name in ('trimesh','usd-core','numpy')}
    except PackageNotFoundError:
        return convert_mesh(source,destination,meters_per_unit=meters_per_unit)
    source_hash=file_digest(source)
    payload={'schema':1,'source':source_hash,'format':source.suffix.lower(),
             'meters_per_unit':meters_per_unit,'versions':versions,
             'converter':file_digest(Path(__file__).with_name('mesh.py'))}
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    root=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'hazardtwin3d'/'mesh-v1'
    try:
        with _locked(root,key):
            entry=root/key
            try:
                saved=json.loads((entry/'manifest.json').read_text())
                size=saved['size']
                valid=(saved['key']==key and len(size)==3 and
                       all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in size) and
                       file_digest(entry/'model.usda')==saved['usd_sha256'])
            except (OSError,ValueError,KeyError,TypeError): valid=False
            if not valid:
                with tempfile.TemporaryDirectory(prefix='.build-',dir=root) as tmp:
                    temporary=Path(tmp)
                    size=convert_mesh(source,temporary/'model.usda',meters_per_unit=meters_per_unit)
                    # A source changed during conversion must never populate the old key.
                    if file_digest(source)!=source_hash:
                        return convert_mesh(source,destination,meters_per_unit=meters_per_unit)
                    (temporary/'manifest.json').write_text(json.dumps({'key':key,'size':size,
                        'usd_sha256':file_digest(temporary/'model.usda')}))
                    if entry.exists(): shutil.rmtree(entry)
                    entry.mkdir()
                    os.replace(temporary/'model.usda',entry/'model.usda')
                    os.replace(temporary/'manifest.json',entry/'manifest.json')
            # A separate file per result: edits cannot poison the shared cache.
            shutil.copy2(entry/'model.usda',destination)
            return list(size)
    except OSError:
        # A read-only/full cache is not a reconstruction failure.
        return convert_mesh(source,destination,meters_per_unit=meters_per_unit)
