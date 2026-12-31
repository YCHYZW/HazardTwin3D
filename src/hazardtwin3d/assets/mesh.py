"""Optional static mesh -> USD geometry conversion; no simulator imports."""
from ..errors import InputError


def convert_mesh(source, destination, *, meters_per_unit=1):
    try:
        import numpy as np
        import trimesh
        from pxr import Usd, UsdGeom, UsdPhysics, Gf
    except ImportError as exc:
        raise InputError('OBJ/STL/PLY/GLB/GLTF conversion requires hazardtwin3d[mesh]') from exc
    try:
        scene = trimesh.load_scene(str(source), process=False)
        # to_geometry applies each scene node transform before combining meshes.
        mesh = scene.to_geometry()
        vertices = np.asarray(mesh.vertices,dtype=float)*meters_per_unit
        faces = np.asarray(mesh.faces,dtype=int)
        if vertices.size==0 or faces.size==0 or not np.isfinite(vertices).all(): raise ValueError('Empty/nonfinite mesh')
        size = np.ptp(vertices,axis=0)
        if (size<=0).any(): raise ValueError('Mesh must have positive extent on all three axes')
        vertices -= (vertices.min(axis=0)+vertices.max(axis=0))/2
        stage = Usd.Stage.CreateNew(str(destination))
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage,1)
        model = UsdGeom.Xform.Define(stage,'/Model');stage.SetDefaultPrim(model.GetPrim())
        body = UsdGeom.Xform.Define(stage,'/Model/base_link')
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        geometry = UsdGeom.Mesh.Define(stage,'/Model/base_link/mesh')
        geometry.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices.tolist()])
        geometry.CreateFaceVertexCountsAttr([3]*len(faces))
        geometry.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
        geometry.CreateSubdivisionSchemeAttr('none')
        geometry.CreateExtentAttr([Gf.Vec3f(*(-size/2).tolist()),Gf.Vec3f(*(size/2).tolist())])
        UsdPhysics.CollisionAPI.Apply(geometry.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(geometry.GetPrim()).CreateApproximationAttr('convexHull')
        stage.GetRootLayer().Save()
        return size.tolist()
    except Exception as exc:
        raise InputError(f'Cannot convert mesh {source}: {exc}') from exc
