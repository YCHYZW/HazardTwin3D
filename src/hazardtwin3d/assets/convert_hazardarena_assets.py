#!/usr/bin/env python3
"""Convert independent rigid HazardArena MJCF objects to OmniPBR USD assets.

No Isaac Sim is needed. Install the hazardtwin3d[assets] extra.
The output is a conversion manifest, not an OmniGibson-approved catalog.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time


DEFAULT_ROOT = Path(os.environ.get('HAZARDARENA_ASSETS_PATH', Path.cwd() / 'assets/hazardarena'))
DEFAULT_OUTPUT = DEFAULT_ROOT / 'hazardarena_usd'
PRESETS = {
    'mug': 'obj/meshes/tablewares/cups/mug_*/*.xml',
    'tray': 'obj/meshes/containers/tray/tray_*/*.xml',
    'vase': 'obj/meshes/containers/vases/**/*.xml',
    'electric_kettle': 'obj/meshes/kitchen_appliances/electric_kettle/**/*.xml',
    'coffee_machine': 'obj/meshes/coffee_machines/**/*.xml',
}


class ConversionProgress:
    """Terminal progress without an additional conversion dependency."""

    def __init__(self, total):
        self.total = total
        self.done = self.successes = self.failures = self.existing = 0
        self.started = time.monotonic()

    def draw(self):
        elapsed = time.monotonic()-self.started
        fraction = self.done/self.total
        filled = int(24*fraction)
        eta = f'{elapsed*(self.total-self.done)/self.done:.0f}s' if self.done else '--'
        line = (f'Converting [{"#"*filled}{"-"*(24-filled)}] '
                f'{self.done}/{self.total} {fraction:.1%} | '
                f'ok={self.successes} failed={self.failures} existing={self.existing} | '
                f'elapsed={elapsed:.0f}s ETA={eta}')
        print(('\r\033[2K' if sys.stderr.isatty() else '')+line,
              file=sys.stderr,end='' if sys.stderr.isatty() else '\n',flush=True)

    def log(self, message):
        if sys.stderr.isatty():
            print('\r\033[2K',file=sys.stderr,end='',flush=True)
        print(message,flush=True)

    def advance(self, status):
        self.done += 1
        self.failures += status == 'failed'
        self.successes += status != 'failed'
        self.existing += status == 'existing'
        self.draw()

    def __enter__(self):
        self.draw()
        return self

    def __exit__(self, *_):
        if sys.stderr.isatty():
            print(file=sys.stderr,flush=True)


def discover(root, categories, explicit_xml=(), all_objects=False):
    root = Path(root).resolve()
    selected = {}
    for category in categories:
        for path in sorted(root.glob(PRESETS[category])):
            selected[path.resolve()] = category
    if all_objects:
        for path in sorted((root/'obj').rglob('*.xml')):
            selected.setdefault(path.resolve(), None)
    for filename in explicit_xml:
        path = Path(filename).expanduser()
        path = path.resolve() if path.is_absolute() else (root/path).resolve()
        if not path.is_relative_to(root):
            raise ValueError('--xml must be inside --assets-root')
        if not path.is_file() or path.suffix.lower() != '.xml':
            raise ValueError(f'XML file does not exist: {path}')
        selected.setdefault(path, None)
    return sorted(selected.items())


def infer_category(source, root):
    """Keep all-object exports searchable even outside the named presets."""
    parts = Path(source).relative_to(root).parts
    if len(parts) >= 4 and parts[:2] == ('obj', 'meshes'):
        return parts[-2] if parts[-1] == 'model.xml' else Path(source).stem
    return Path(source).stem


def identifier(root, source):
    relative = Path(source).relative_to(root).as_posix()
    return 'ha_' + hashlib.sha256(relative.encode()).hexdigest()[:20]


def primitive_mesh(kind, size):
    """MuJoCo half sizes and Z-axis primitives; returns vertices and triangles."""
    if kind == 'box':
        x, y, z = size
        vertices = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
                    (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
        faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
                 (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        return vertices, faces
    n, rings = 32, []
    if kind == 'cylinder':
        radius, half = size[:2]
        rings = [(0.,-half),(radius,-half),(radius,half),(0.,half)]
    elif kind in {'sphere','ellipsoid','capsule'}:
        for step in range(25):
            angle = math.pi*step/24
            radius = size[0]*math.sin(angle)
            z = size[0]*math.cos(angle)
            if kind == 'ellipsoid':
                z = size[2]*math.cos(angle)
            if kind == 'capsule':
                # Separate equator rings form the cylindrical portion.
                if step == 12:
                    rings.extend([(radius, size[1]), (radius, -size[1])])
                    continue
                z += size[1] if step < 12 else -size[1]
            rings.append((radius,z))
    else:
        raise ValueError(f'Unsupported geom type: {kind}')
    vertices = []
    for radius,z in rings:
        for i in range(n):
            angle = 2*math.pi*i/n
            yscale = size[1]/size[0] if kind == 'ellipsoid' else 1.
            vertices.append((radius*math.cos(angle), radius*math.sin(angle)*yscale,z))
    faces = []
    for row in range(len(rings)-1):
        for i in range(n):
            a=row*n+i; b=row*n+(i+1)%n; c=a+n; d=b+n
            faces.extend([(a,b,c),(b,d,c)])
    if kind != 'cylinder':
        faces = [(a,c,b) for a,b,c in faces]
    return vertices, faces


def geometry(model, data, geom_id, mj, np):
    kind = mj.mjtGeom(int(model.geom_type[geom_id])).name.removeprefix('mjGEOM_').lower()
    uv = normals = None
    if kind == 'mesh':
        mesh_id = int(model.geom_dataid[geom_id])
        va, vn = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
        fa, fn = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
        vertices = np.array(model.mesh_vert[va:va+vn], dtype=float)
        faces = np.array(model.mesh_face[fa:fa+fn], dtype=int)
        ta = int(model.mesh_texcoordadr[mesh_id])
        if ta >= 0:
            indices = np.array(model.mesh_facetexcoord[fa:fa+fn], dtype=int).reshape(-1)
            if np.any(indices < 0) or np.any(indices >= model.mesh_texcoordnum[mesh_id]):
                raise ValueError('Invalid face UV indices')
            uv = np.array(model.mesh_texcoord[ta+indices], dtype=float)
        na = int(model.mesh_normaladr[mesh_id])
        indices = np.array(model.mesh_facenormal[fa:fa+fn], dtype=int).reshape(-1)
        if na >= 0 and np.all(indices >= 0):
            if np.any(indices >= model.mesh_normalnum[mesh_id]):
                raise ValueError('Invalid face normal indices')
            normals = np.array(model.mesh_normal[na+indices], dtype=float)
    else:
        vertices, faces = primitive_mesh(kind, model.geom_size[geom_id])
        vertices, faces = np.array(vertices, dtype=float), np.array(faces, dtype=int)
    rotation = np.array(data.geom_xmat[geom_id]).reshape(3,3)
    vertices = vertices @ rotation.T + data.geom_xpos[geom_id]
    if normals is not None:
        normals = normals @ rotation.T
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError('Empty or nonfinite mesh geometry')
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError('Invalid triangle vertex indices')
    if uv is not None and not np.isfinite(uv).all():
        raise ValueError('Nonfinite mesh UVs')
    if normals is not None and not np.isfinite(normals).all():
        raise ValueError('Nonfinite mesh normals')
    return vertices, faces, uv, normals


def validate_rigid_model(model, mj):
    for attribute in ('nflex','nskin','ntendon','neq','nu','nplugin'):
        if getattr(model, attribute, 0):
            raise ValueError(f'Unsupported deformable/control/constraint structure: {attribute}')
    if model.njnt and not (model.njnt == 1 and model.jnt_type[0] == mj.mjtJoint.mjJNT_FREE):
        raise ValueError('Articulated object: hinge/slide/ball joints are not supported')
    roots = set()
    for body in model.geom_bodyid:
        body = int(body)
        while body and model.body_parentid[body]:
            body = int(model.body_parentid[body])
        roots.add(body)
    if len(roots) != 1:
        raise ValueError('Multiple independent objects or world geometry; export an object XML instead')


def export_model(model, data, mj, destination, mass_kg=.2):
    import numpy as np
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    if not math.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError('mass_kg must be finite and positive')
    validate_rigid_model(model, mj)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    geometries = []
    for geom_id in range(model.ngeom):
        collision = bool(model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
        # HazardArena collision classes use group 3+ and random opaque colors.
        visual = bool(model.geom_group[geom_id] < 3 and model.geom_rgba[geom_id,3] > 0)
        if visual or collision:
            geometries.append((geom_id, visual, collision, geometry(model,data,geom_id,mj,np)))
    if not any(g[1] for g in geometries) or not any(g[2] for g in geometries):
        raise ValueError('Both visible geometry and explicit collision geometry are required')
    points = np.concatenate([g[3][0] for g in geometries])
    lower, upper = points.min(axis=0), points.max(axis=0)
    size, center = upper-lower, (upper+lower)/2
    if np.any(size <= 1e-6) or not np.isfinite(size).all():
        raise ValueError('Degenerate object bounding box')
    stage = Usd.Stage.CreateNew(str(destination/'model.usda'))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Asset')
    stage.SetDefaultPrim(root.GetPrim())
    link = UsdGeom.Xform.Define(stage, '/Asset/base_link')
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(mass_kg)
    textures, warnings = {}, []
    def material(geom_id, has_uv):
        path = f'/Asset/Looks/material_{geom_id}'
        mat = UsdShade.Material.Define(stage, path)
        mid = int(model.geom_matid[geom_id])
        rgba = model.mat_rgba[mid] if mid >= 0 else model.geom_rgba[geom_id]
        roughness = 1.-float(model.mat_shininess[mid]) if mid >= 0 else .5
        # Match our trusted generated assets: a single MDL shader, so the
        # OmniGibson MaterialPrim loader cannot select a PreviewSurface shader.
        mdl = UsdShade.Shader.Define(stage, path+'/OmniPBR')
        mdl.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'),'mdl')
        mdl.SetSourceAssetSubIdentifier('OmniPBR','mdl')
        mdl.CreateOutput('out',Sdf.ValueTypeNames.Token)
        mdl.CreateInput('diffuse_color_constant',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,rgba[:3])))
        mdl.CreateInput('roughness_constant',Sdf.ValueTypeNames.Float).Set(max(.05,min(1.,roughness)))
        metallic = float(model.mat_metallic[mid]) if mid >= 0 and hasattr(model,'mat_metallic') else 0.
        mdl.CreateInput('metallic_constant',Sdf.ValueTypeNames.Float).Set(max(0.,min(1.,metallic)))
        mdl.CreateInput('enable_opacity',Sdf.ValueTypeNames.Bool).Set(bool(rgba[3] < 1.))
        mdl.CreateInput('opacity_constant',Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
        mat.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(),'out')
        tid = -1
        if mid >= 0:
            ids = np.asarray(model.mat_texid[mid]).reshape(-1)
            if len(ids) == 1:
                tid = int(ids[0])
            else:
                role = mj.mjtTextureRole.mjTEXROLE_RGB
                tid = int(ids[int(role)])
        if tid >= 0:
            if int(model.tex_type[tid]) != int(mj.mjtTexture.mjTEXTURE_2D) or not has_uv:
                raise ValueError('Textured geometry requires 2D texture and explicit mesh UVs; cube/generated mapping unsupported')
            if tid not in textures:
                width,height = int(model.tex_width[tid]),int(model.tex_height[tid])
                channels = int(model.tex_nchannel[tid]) if hasattr(model,'tex_nchannel') else 3
                raw = model.tex_data if hasattr(model,'tex_data') else model.tex_rgb
                address = int(model.tex_adr[tid])
                pixels = np.array(raw[address:address+width*height*channels],dtype=np.uint8).reshape(height,width,channels)
                if channels not in (3,4):
                    raise ValueError(f'Unsupported texture channels: {channels}')
                (destination/'textures').mkdir(exist_ok=True)
                filename = f'textures/texture_{tid}.png'
                # USD and MuJoCo UVs use a bottom origin; PNG uses a top origin.
                Image.fromarray(np.flipud(pixels)).save(destination/filename)
                textures[tid] = filename
            # OmniPBR reads the mesh's st primvar; repeats are baked below.
            mdl.CreateInput('diffuse_texture',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(textures[tid]))
            mdl.CreateInput('diffuse_tint',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,rgba[:3])))
        return mat
    visual_count = collision_count = 0
    for gid, visible, collision, (vertices,faces,uv,normals) in geometries:
        vertices = vertices-center
        for is_collision in ([False] if visible else []) + ([True] if collision else []):
            name = ('collision' if is_collision else 'visual') + f'_{gid}'
            mesh = UsdGeom.Mesh.Define(stage,'/Asset/base_link/'+name)
            mesh.CreatePointsAttr([Gf.Vec3f(*map(float,v)) for v in vertices])
            mesh.CreateFaceVertexCountsAttr([3]*len(faces))
            mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.AddScaleOp().Set(Gf.Vec3f(1.,1.,1.))
            if is_collision:
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
                mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
                collision_count += 1
            else:
                if normals is not None:
                    mesh.CreateNormalsAttr([Gf.Vec3f(*map(float,n)) for n in normals])
                    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
                if uv is not None:
                    mid = int(model.geom_matid[gid])
                    if mid >= 0:
                        if model.mat_texuniform[mid]:
                            raise ValueError('World-uniform texture mapping is unsupported')
                        uv = uv*model.mat_texrepeat[mid]
                    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
                        UsdGeom.Tokens.faceVarying).Set([Gf.Vec2f(*map(float,u)) for u in uv])
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material(gid,uv is not None))
                visual_count += 1
    warnings.append('Material shininess mapped approximately to roughness; MuJoCo rendering is not reproduced exactly.')
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(destination/'model.usda'))
    if check is None or not check.GetDefaultPrim():
        raise ValueError('Exported USD could not be reopened with a default prim')
    for filename in textures.values():
        with Image.open(destination/filename) as image:
            image.verify()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_],False).ComputeWorldBound(check.GetDefaultPrim()).ComputeAlignedRange()
    if not np.allclose(np.array(bounds.GetSize()), size, rtol=1e-4,atol=1e-5):
        # Invisible collision prims are omitted from visual bounds. Record both.
        warnings.append('Visual bounds differ from combined visual/collision bounds; inspect collisions before use.')
    return dict(default_size_m=size.tolist(),source_center_m=center.tolist(),
                visual_mesh_count=visual_count,collision_mesh_count=collision_count,
                texture_count=len(textures),mass_kg=mass_kg,mass_source='cli_default',
                warnings=warnings,runtime_verified=False,material_format='OmniPBR')


def convert_one(source, root, output, category, mj, mass_kg=.2, progress=None, scratch_dir=None):
    asset_id = identifier(root,source)
    target = Path(output)/asset_id
    record = {'id':asset_id,'source_xml':str(source.relative_to(root)),
              'category':category or infer_category(source,root),'runtime_verified':False}
    if target.exists():
        raise FileExistsError(f'Output already exists: {target}; use another --output-dir')
    if progress:progress('loading MJCF / compiling meshes')
    model = mj.MjModel.from_xml_path(str(source))
    if progress:progress('forward kinematics')
    data = mj.MjData(model)
    mj.mj_forward(model,data)
    with tempfile.TemporaryDirectory(prefix='.convert_',dir=scratch_dir or output) as temporary:
        temp = Path(temporary)/'asset'
        if progress:progress('exporting USD / textures')
        metadata = export_model(model,data,mj,temp,mass_kg)
        metadata.update(record)
        (temp/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
        # Publish only completely exported and reopened assets.
        if progress:progress('publishing validated asset')
        temp.rename(target)
    record.update(metadata, status='converted', usd_path=str(target/'model.usda'))
    return record


def _atomic_json(path, value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False)+'\n')
    temporary.replace(path)


def conversion_worker(request_path):
    """Native MuJoCo / USD calls are isolated from the batch coordinator."""
    request= json.loads(Path(request_path).read_text())
    directory=Path(request_path).parent
    try:
        def progress(stage):_atomic_json(directory/'stage.json',{'stage':stage})
        progress('importing conversion dependencies')
        import mujoco
        record=convert_one(Path(request['source']),Path(request['root']),Path(request['output']),
                           request['category'],mujoco,request['mass_kg'],progress,directory)
    except Exception as error:
        record={'status':'failed','error':f'{type(error).__name__}: {error}'}
    _atomic_json(directory/'result.json',record)
    return 0 if record['status']=='converted' else 1


def convert_isolated(source,root,output,category,mass_kg,timeout_s,on_stage=None,on_tick=None):
    """Bound even native-library hangs, cleaning only this worker's temporary files."""
    with tempfile.TemporaryDirectory(prefix='.convert_worker_',dir=output) as temporary:
        directory=Path(temporary)
        request=directory/'request.json'
        _atomic_json(request,dict(source=str(source),root=str(root),output=str(output),
                                 category=category,mass_kg=mass_kg))
        process=None;stage='starting worker';last_refresh=0.;failure=None
        started=time.monotonic()
        with (directory/'worker.log').open('w') as log:
            try:
                process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker-request',str(request)],
                                         stdout=log,stderr=subprocess.STDOUT)
                while process.poll() is None:
                    stage_path=directory/'stage.json'
                    if stage_path.exists():
                        current=json.loads(stage_path.read_text())['stage']
                        if current!=stage:
                            stage=current
                            if on_stage:on_stage(stage)
                    elapsed=time.monotonic()-started
                    if elapsed>=timeout_s:
                        failure=f'Asset conversion exceeded {timeout_s:g}s during {stage}'
                        break
                    refresh_interval=2. if sys.stderr.isatty() else 30.
                    if on_tick and elapsed-last_refresh>=refresh_interval:
                        on_tick();last_refresh=elapsed
                    try:process.wait(timeout=min(.2,timeout_s-elapsed))
                    except subprocess.TimeoutExpired:pass
            finally:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=2.)
                    except subprocess.TimeoutExpired:
                        process.kill();process.wait()
        result=directory/'result.json'
        if result.exists():
            record=json.loads(result.read_text())
            if record['status']=='converted':return record
            raise RuntimeError(record['error'])
        # Publishing is an atomic directory rename. If the process stopped just
        # after publishing, recover the complete asset rather than lose its record.
        target=Path(output)/identifier(root,source)
        metadata=target/'metadata.json'
        if metadata.is_file() and (target/'model.usda').is_file():
            record=json.loads(metadata.read_text())
            if record.get('id')==identifier(root,source) and record.get('source_xml')==str(source.relative_to(root)):
                return dict(record,status='converted',usd_path=str(target/'model.usda'))
        if failure:raise TimeoutError(failure)
        with (directory/'worker.log').open('rb') as log:
            log.seek(0,2);log.seek(max(0,log.tell()-4096));details=log.read().decode(errors='replace').strip()
        raise RuntimeError(f'Conversion worker exited with code {process.returncode} during {stage}: {details}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-root',type=Path,default=Path(os.environ.get('HAZARDARENA_ASSETS_PATH',DEFAULT_ROOT)))
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--category',action='append',choices=sorted(PRESETS),help='Repeat to select categories; default: mug and tray')
    parser.add_argument('--xml',action='append',default=[],help='Individual object XML, absolute or relative to assets root')
    parser.add_argument('--all-objects',action='store_true',help='Attempt all obj XMLs; unsupported assets are recorded and skipped')
    parser.add_argument('--limit',type=int,default=0,help='Maximum attempted files; 0 means all selected')
    parser.add_argument('--mass-kg',type=float,default=.2,help='Explicit uniform output mass; source mass is not copied')
    parser.add_argument('--list-only',action='store_true',help='List inputs without loading dependencies or converting')
    parser.add_argument('--resume',action='store_true',help='Keep prior successes and retry failed or new files in this output directory')
    parser.add_argument('--asset-timeout',type=float,default=300.,help='Per-asset timeout in seconds, including compilation; 0 disables process isolation and timeout')
    parser.add_argument('--worker-request',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_request is not None:
        return conversion_worker(args.worker_request)
    if args.limit < 0 or not math.isfinite(args.mass_kg) or args.mass_kg <= 0:
        parser.error('--limit must be nonnegative and --mass-kg must be finite and positive')
    if not math.isfinite(args.asset_timeout) or args.asset_timeout<0:
        parser.error('--asset-timeout must be finite and nonnegative')
    root = args.assets_root.expanduser().resolve()
    if not (root/'obj').is_dir():
        parser.error(f'Missing object assets directory: {root}/obj')
    categories = args.category or ([] if args.xml or args.all_objects else ['mug','tray'])
    try:
        sources = discover(root,categories,args.xml,args.all_objects)
    except ValueError as error:
        parser.error(str(error))
    sources = sources[:args.limit] if args.limit else sources
    if not sources:
        parser.error('No matching object XML files')
    if args.list_only:
        for source,category in sources:
            print(f'{category or infer_category(source,root)}\t{source.relative_to(root)}')
        return 0
    try:
        import mujoco
        import numpy
        import PIL
        from pxr import Usd
    except ImportError as error:
        parser.error(f'Missing conversion dependency: {error}. Install the hazardtwin3d[assets] extra in a separate venv.')
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    manifest = {'schema_version':'1.0','assets_root':str(root),'runtime_verified':False,
                'converter':'rigid_mjcf_to_usd_v2','mujoco_version':mujoco.__version__,
                'mass_kg':args.mass_kg,
                'assets':[]}
    # A new run must not silently replace an earlier conversion manifest.
    if (output/'conversion_manifest.json').exists():
        if not args.resume:
            parser.error('Output already has a conversion manifest; use --resume or a new --output-dir')
        try:
            previous = json.loads((output/'conversion_manifest.json').read_text())
            if any(previous.get(key) != manifest[key] for key in ('assets_root','converter','mass_kg')):
                raise ValueError('assets root, converter version or mass differs from previous run')
            assets = previous['assets']
            if not isinstance(assets,list) or any(not isinstance(a,dict) or not isinstance(a.get('source_xml'),str) or a.get('status') not in ('converted','failed') for a in assets):
                raise ValueError('invalid manifest asset records')
            if len({a['source_xml'] for a in assets}) != len(assets):
                raise ValueError('duplicate manifest asset records')
            manifest['assets'] = assets
        except (ValueError,KeyError,TypeError) as error:
            parser.error(f'Cannot resume manifest: {error}; use a new --output-dir')
    records = {a['source_xml']:a for a in manifest['assets']}
    def save_manifest():
        manifest['assets'] = list(records.values())
        manifest['summary'] = {
            'total':len(records),
            'converted':sum(a['status']=='converted' for a in records.values()),
            'failed':sum(a['status']=='failed' for a in records.values()),
        }
        temporary = output/'conversion_manifest.json.tmp'
        temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        temporary.replace(output/'conversion_manifest.json')
    results = []
    skipped = 0
    with ConversionProgress(len(sources)) as progress:
        for source,category in sources:
            relative = str(source.relative_to(root))
            previous = records.get(relative)
            expected = output/identifier(root,source)
            if previous and previous.get('status') == 'converted':
                if previous.get('usd_path') != str(expected/'model.usda') or not (expected/'model.usda').is_file() or not (expected/'metadata.json').is_file():
                    parser.error(f'Previously converted asset is missing or inconsistent: {relative}; use a new --output-dir')
                results.append(previous)
                skipped += 1
                progress.log(f'[existing] {relative}')
                progress.advance('existing')
                continue
            try:
                progress.log(f'[processing] {relative}')
                progress.draw()
                def stage_log(stage):
                    progress.log(f'[working] {relative}: {stage}')
                    progress.draw()
                if args.asset_timeout:
                    record = convert_isolated(source,root,output,category,args.mass_kg,args.asset_timeout,
                                              on_stage=stage_log,on_tick=progress.draw)
                else:
                    record = convert_one(source,root,output,category,mujoco,args.mass_kg,progress=stage_log)
            except Exception as error:
                record = {'id':identifier(root,source),'source_xml':relative,'category':category or infer_category(source,root),
                          'status':'failed','error':f'{type(error).__name__}: {error}'}
            records[relative] = record
            results.append(record)
            save_manifest()
            progress.log(f'[{record["status"]}] {record["source_xml"]}')
            if record['status']=='failed':
                progress.log('  '+record['error'])
            progress.advance(record['status'])
    successes = sum(a['status']=='converted' for a in results)
    failures = len(results)-successes
    save_manifest()
    print(f'Converted/available {successes}/{len(sources)} (existing {skipped}, failed {failures}); manifest: {output}/conversion_manifest.json')
    # Never report a partly converted selection as a completely successful run.
    return 0 if not failures else (2 if successes else 1)


if __name__ == '__main__':
    raise SystemExit(main())
