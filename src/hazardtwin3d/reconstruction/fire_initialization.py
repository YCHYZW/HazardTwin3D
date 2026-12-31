"""Apply authored fire bbox semantics before the first physics step."""
from contextlib import contextmanager
from .io import write_json

# Optional read-only observer used by the offline acceptance worker.
PREPHYSICS_OBSERVER = None


def baked_fire_layout(resolved):
    return bool(resolved.get('fire_effects') and resolved.get('fire_initialization_baked', {}).get('version') == 1)


@contextmanager
def fire_prephysics_layout(og, resolved, output_dir):
    """Normalize coordinates while stopped, without searching or settling poses.

    The environment ordinarily treats DatasetObject positions as root poses.
    These project configs instead author bbox centers. Applying that conversion
    after Environment construction allows dynamic bodies to fall before being
    teleported back. Correct the coordinate interpretation before physics starts.
    """
    if not baked_fire_layout(resolved):
        yield
        return
    import torch
    from omnigibson.utils.transform_utils import pose_transform
    environment = og.Environment
    original = environment._load_objects
    original_sensors = environment._load_external_sensors
    records = []

    def load_objects(env):
        original(env)
        if not og.sim.is_stopped():
            raise RuntimeError('Fire authored layout must be placed before physics starts')
        scene_p, scene_q = env.scene.get_position_orientation()
        for config in resolved['omnigibson_config']['objects']:
            if config.get('type') != 'DatasetObject':
                continue
            obj = env.scene.object_registry('name', config['name'])
            if obj is None:
                raise RuntimeError('Missing fire DatasetObject: ' + config['name'])
            before = obj.get_position_orientation()[0].cpu().tolist()
            position, orientation = pose_transform(
                scene_p, scene_q, torch.tensor(config['position'], dtype=torch.float32),
                torch.tensor(config['orientation'], dtype=torch.float32))
            obj.set_bbox_center_position_orientation(position, orientation)
            records.append(dict(object_id=obj.name, root_before_m=before,
                                root_after_m=obj.get_position_orientation()[0].cpu().tolist(),
                                requested_bbox_center_m=config['position'],
                                semantics='bbox_to_root_before_physics', simulation_stopped=True))
        write_json(output_dir / 'fire_prephysics_layout.json', dict(
            method='authored_bbox_centers_before_physics', coordinate_conversions=records,
            physical_properties_modified=False, support_search_performed=False))
    def load_sensors(env):
        original_sensors(env)
        # Robots are loaded after objects. Observe only once the complete
        # authored inventory exists, still before Environment starts physics.
        if PREPHYSICS_OBSERVER is not None:
            PREPHYSICS_OBSERVER(env, resolved, records)

    environment._load_objects = load_objects
    environment._load_external_sensors = load_sensors
    try:
        yield
    finally:
        environment._load_objects = original
        environment._load_external_sensors = original_sensors
