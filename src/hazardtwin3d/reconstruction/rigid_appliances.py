"""Scene-local rigid appliances; never modify the shared asset library."""
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def rigid_appliance_guard(resolved, directory, records):
    names = set(resolved.get('rigid_appliances', [])) | set(resolved.get('fixed_articulations', []))
    if not names:
        yield
        return
    from omnigibson.objects.usd_object import USDObject
    from hazardtwin3d.simulation.usd_object import USDObject as ProjectUSDObject
    originals = {cls: cls._prepare_to_load for cls in (USDObject, ProjectUSDObject)}
    seen = set()

    def wrap(original):
        def prepare(obj):
            source = original(obj)
            if obj.name not in names:
                return source
            from pxr import Usd, Sdf
            stage = Usd.Stage.Open(source)
            joints = [str(p.GetPath()) for p in stage.Traverse()
                      if p.GetTypeName() in ('PhysicsRevoluteJoint', 'PhysicsPrismaticJoint',
                                            'PhysicsSphericalJoint', 'PhysicsDistanceJoint', 'PhysicsJoint')]
            layer = Sdf.Layer.CreateAnonymous('rigid_appliance.usda')
            layer.subLayerPaths = [str(Path(source).resolve())]
            layer.defaultPrim = stage.GetDefaultPrim().GetName()
            edited = Usd.Stage.Open(layer)
            for path in joints:
                edited.OverridePrim(path).SetTypeName('PhysicsFixedJoint')
            out = Path(directory) / 'rigid_appliances'
            out.mkdir(parents=True, exist_ok=True)
            path = out / (obj.name + '.usda')
            layer.Export(str(path))
            records.append(dict(object_id=obj.name, converted_joints=joints,
                                source_asset=str(obj._usd_path),
                                whole_object_fixed_to_world=obj.name in resolved.get('fixed_articulations', [])))
            seen.add(obj.name)
            return str(path)

        return prepare

    for cls, original in originals.items():
        cls._prepare_to_load = wrap(original)
    try:
        yield
        if names != seen:
            raise RuntimeError('Rigid appliance assets not loaded: ' + str(sorted(names-seen)))
    finally:
        for cls, original in originals.items():
            cls._prepare_to_load = original


def verify_rigid_appliances(env, resolved, records=None):
    fixed = set(resolved.get('fixed_articulations', []))
    names = set(resolved.get('rigid_appliances', [])) | fixed
    for name in names:
        obj = env.scene.object_registry('name', name)
        if obj is None or obj.n_joints or bool(obj.fixed_base) != (name in fixed):
            raise RuntimeError('Rigid assembly joint count or base fixation mismatch: ' + name)
        if name not in fixed:
            obj._electrical_rigid_assembly = True
        for record in records or []:
            if record['object_id'] == name:
                record.update(movable_joint_count=obj.n_joints, rigid_links=list(obj.links), verified=True)
