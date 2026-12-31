"""Recover valid source USD joint axes lost during simulator initialization."""
from contextlib import contextmanager


@contextmanager
def source_joint_axis_guard(repairs, usd_object_cls=None, joint_cls=None, usd=None):
    if usd_object_cls is None:
        from omnigibson.objects.usd_object import USDObject
        from omnigibson.prims.joint_prim import JointPrim
        usd_object_cls, joint_cls = USDObject, JointPrim
    original_load = usd_object_cls._prepare_to_load
    original_axis = joint_cls.axis
    source_axes = {}
    recorded = set()

    def prepare(obj):
        nonlocal usd
        path = original_load(obj)
        if usd is None:
            # Environment launches Kit before loading objects. Entering this
            # guard happens before that launch, when pxr may not be importable.
            # Import directly here so early lazy-import failures are not cached
            # and genuine USD dependency errors retain their original message.
            from pxr import Usd
            usd = Usd
        stage = usd.Stage.Open(path)
        root = stage.GetDefaultPrim()
        if not root or not root.IsValid():
            return path
        prefix = str(root.GetPath()).rstrip('/')
        for prim in stage.Traverse():
            if prim.GetTypeName() not in ('PhysicsPrismaticJoint', 'PhysicsRevoluteJoint'):
                continue
            axis = prim.GetAttribute('physics:axis').Get()
            prim_path = str(prim.GetPath())
            if axis in ('X', 'Y', 'Z') and prim_path.startswith(prefix + '/'):
                target = obj.prim_path.rstrip('/') + prim_path[len(prefix):]
                source_axes[target] = (axis, obj.name, obj._usd_path)
        return path

    def axis(joint):
        value = original_axis.fget(joint)
        if value in ('X', 'Y', 'Z'):
            return value
        source = source_axes.get(joint.prim_path)
        if source is None:
            raise ValueError(f'Invalid joint axis {value!r} at {joint.prim_path}; '
                             'no valid corresponding source USD axis is available')
        recovered, object_id, asset_path = source
        if joint.prim_path not in recorded:
            repairs.append(dict(type='source_joint_axis', object_id=object_id,
                                joint_path=joint.prim_path, previous_axis=value,
                                effective_axis=recovered, source_asset=asset_path))
            recorded.add(joint.prim_path)
            print(f'[joint-compat] {object_id}: {joint.prim_path} axis '
                  f'{value!r} -> {recovered} from source USD', flush=True)
        return recovered

    usd_object_cls._prepare_to_load = prepare
    joint_cls.axis = property(axis, original_axis.fset, original_axis.fdel, original_axis.__doc__)
    try:
        yield
    finally:
        usd_object_cls._prepare_to_load = original_load
        joint_cls.axis = original_axis
