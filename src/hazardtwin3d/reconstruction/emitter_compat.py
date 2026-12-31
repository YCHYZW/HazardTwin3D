"""Keep newly created native emitter helpers in their parent's local frame."""
from contextlib import contextmanager


@contextmanager
def local_emitter_frame_guard(repairs, xform_cls=None, usd_geom=None, gf=None):
    """Avoid a lossy world-pose round trip under nonuniformly scaled assets.

    Only untouched helper spheres created by OG are eligible. Existing authored
    transforms and all collision geometry still use the original validation.
    """
    if xform_cls is None:
        from omnigibson.prims.xform_prim import XFormPrim
        xform_cls = XFormPrim
    original = xform_cls._set_xform_properties

    def initialize(obj):
        nonlocal usd_geom, gf
        prim = obj.prim
        if (prim.GetName() != 'emitter' or prim.GetTypeName() != 'Sphere'
                or not obj.name.endswith('_emitter')):
            return original(obj)
        if usd_geom is None:
            from pxr import UsdGeom, Gf
            usd_geom, gf = UsdGeom, Gf
        xform = usd_geom.Xformable(prim)
        if xform.GetOrderedXformOps() or xform.GetResetXformStack():
            return original(obj)
        xform.AddTranslateOp(usd_geom.XformOp.PrecisionDouble).Set(gf.Vec3d(0, 0, 0))
        xform.AddOrientOp(usd_geom.XformOp.PrecisionDouble).Set(gf.Quatd(1))
        xform.AddScaleOp(usd_geom.XformOp.PrecisionDouble).Set(gf.Vec3d(1, 1, 1))
        repairs.append({'prim_path': str(prim.GetPath()), 'method': 'new_emitter_local_identity'})

    xform_cls._set_xform_properties = initialize
    try:
        yield
    finally:
        xform_cls._set_xform_properties = original
