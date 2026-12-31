"""Synchronize authored transforms with PhysX queries without advancing time."""


def synchronize_scene_queries(sim, pose_api=None):
    # Use the same zero-time update as OmniGibson's contact-view initialization.
    # Rendering / invalidating pose caches alone does not update PhysX raycasts.
    if sim.currently_stepping:
        raise RuntimeError('Cannot synchronize scene queries during a physics step')
    if not sim.is_playing():
        raise RuntimeError('Scene-query synchronization requires a playing simulator')
    if pose_api is None:
        from omnigibson.utils.usd_utils import PoseAPI
        pose_api = PoseAPI
    sim.pi.update_simulation(elapsedStep=0, currentTime=sim.current_time)
    sim.psi.fetch_results()
    pose_api.invalidate()
