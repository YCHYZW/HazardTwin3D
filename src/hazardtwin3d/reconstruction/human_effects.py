"""Full-person bindings reuse native blade detection, visuals and saved injury state."""
from .hand_effects import HandEffect
from .scene_effects import SceneEffects,restore_effect_manager


class HumanEffect(HandEffect):
    target_key='person_id'
    contact_event='blade_person_contact'
    profile='human_risk'
    mark_scale=(.070,.045,.003)
    drop_scale=(.006,.006,.009)
    drop_fall_m=.30
    drop_spread_m=.025


class HumanEffects(SceneEffects):
    def __init__(self,og,env,resolved):
        super().__init__(og,env,resolved,resolved.get('human_effects',[]),HumanEffect,'Human',('person_id','knife_id'))


def bind_human_effects(og,env,resolved,saved=None):
    return restore_effect_manager(HumanEffects(og,env,resolved),saved)
