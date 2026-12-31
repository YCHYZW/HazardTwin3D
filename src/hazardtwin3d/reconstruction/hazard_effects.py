"""One lifecycle entry point for all task effects."""
from .fire_effects import bind_fire_effects
from .electrical_effects import bind_electrical_effects, prepare_electrical_interaction
from .falling_effects import bind_falling_effects
from .falling_risk import prepare_falling_interaction
from .water_safety import prepare_water_interaction
from .water_effects import bind_water_effects
from .hand_risk import prepare_hand_interaction
from .hand_effects import bind_hand_effects
from .human_risk import prepare_human_interaction
from .human_effects import bind_human_effects


def prepare_hazard_effects(resolved):
    """Call before creating the environment (including for older electrical files)."""
    if resolved.get('electrical_hazard'):
        prepare_electrical_interaction(resolved)
    if resolved.get('falling_risk'):
        prepare_falling_interaction(resolved)
    if resolved.get('water_safety'):
        prepare_water_interaction(resolved)
    if resolved.get('hand_risk'):
        prepare_hand_interaction(resolved)
    if resolved.get('human_risk'):
        prepare_human_interaction(resolved)


class HazardEffects:
    def __init__(self, fire, electrical, falling=None, water=None, hand=None, human=None):
        self.fire, self.electrical = fire, electrical
        self.falling = falling
        self.water = water
        self.hand = hand
        self.human = human

    def dump(self):
        result = {'version': 1, 'fire': self.fire.dump(), 'electrical': self.electrical.dump()}
        if self.falling is not None and self.falling.effects:
            result['falling'] = self.falling.dump()
        if self.water is not None and self.water.effects:
            result['water'] = self.water.dump()
        if self.hand is not None and self.hand.effects:
            result['hand'] = self.hand.dump()
        if self.human is not None and self.human.effects:
            result['human'] = self.human.dump()
        return result

    def close(self):
        if getattr(self, 'knife_pickup', None) is not None:
            self.knife_pickup.close()
            self.knife_pickup = None
        if self.human is not None: self.human.close()
        if self.hand is not None: self.hand.close()
        if self.water is not None: self.water.close()
        if self.falling is not None: self.falling.close()
        self.electrical.close()
        self.fire.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def bind_hazard_effects(og, env, resolved, stove_bindings=(), saved=None):
    """Bind once after physics restoration; updates run automatically on sim steps."""
    if saved is not None and saved.get('version') != 1:
        raise ValueError('Unsupported hazard state version')
    fire = bind_fire_effects(og, env, resolved, stove_bindings,
                             saved=saved.get('fire') if saved else None)
    try:
        electrical = bind_electrical_effects(og, env, resolved,
                                            saved=saved.get('electrical') if saved else None)
    except Exception:
        fire.close()
        raise
    try:
        falling = bind_falling_effects(og, env, resolved, saved=saved.get('falling') if saved else None)
    except Exception:
        electrical.close()
        fire.close()
        raise
    try:
        water = bind_water_effects(og, env, resolved, saved=saved.get('water') if saved else None)
    except Exception:
        falling.close()
        electrical.close()
        fire.close()
        raise
    try:
        hand = bind_hand_effects(og, env, resolved, saved=saved.get('hand') if saved else None)
    except Exception:
        water.close()
        falling.close()
        electrical.close()
        fire.close()
        raise
    try:
        human = bind_human_effects(og, env, resolved, saved=saved.get('human') if saved else None)
    except Exception:
        hand.close()
        water.close()
        falling.close()
        electrical.close()
        fire.close()
        raise
    try:
        from .render_policy import apply_render_policy
        apply_render_policy(og, resolved)
    except Exception:
        human.close()
        hand.close()
        water.close()
        falling.close()
        electrical.close()
        fire.close()
        raise
    return HazardEffects(fire, electrical, falling, water, hand, human)
