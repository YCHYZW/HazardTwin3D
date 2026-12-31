"""Shared post-physics lifecycle, binding validation and JSON state restoration."""
from copy import deepcopy
from uuid import uuid4
from .fire_effects import edit_visual_usd


class SceneEffects:
    def __init__(self, og, env, resolved, bindings, factory, kind, binding_keys):
        self.og, self.effects = og, []
        self.kind, self.binding_keys = kind.lower(), binding_keys
        self.root = f'/World/DigitalCousins{kind}/effect_'+uuid4().hex
        self.closed = self.registered = False
        self.bindings = bindings
        self.previous_update = og.sim._non_physics_step if self.bindings else None
        attribute = f'_{self.kind}_effect_hook'
        # Look through other effects' wrappers so mixed profiles cannot duplicate a manager.
        current = self.previous_update
        while current is not None:
            if getattr(current, attribute, False):
                raise RuntimeError(f'{kind} effects are already bound; close the previous manager first')
            current = getattr(current, '_previous_effect_update', None)
        try:
            for i, binding in enumerate(bindings):
                self.effects.append(factory(og, env, resolved, binding, self.root+f'/incident_{i}'))
            if self.effects:
                self.last_sim_time = float(og.sim.current_time)
                def after_step():
                    result = self.previous_update()
                    now = float(og.sim.current_time)
                    dt = max(0., now-self.last_sim_time)
                    self.last_sim_time = now
                    if og.sim.is_playing(): self.update(dt)
                    return result
                setattr(after_step, attribute, True)
                after_step._previous_effect_update = self.previous_update
                self.step_hook = after_step
                og.sim._non_physics_step = after_step
                self.registered = True
        except Exception:
            self.close()
            raise

    def update(self, dt):
        for effect in self.effects: effect.update(float(dt))

    def dump(self):
        return {'version': 1, 'effects': [effect.report() for effect in self.effects]}

    def restore(self, saved):
        if saved.get('version') != 1:
            raise ValueError(f'Unsupported {self.kind} state version')
        key = lambda item: tuple(item[field] for field in self.binding_keys)
        entries = {key(item):item for item in saved['effects']}
        if len(entries) != len(saved['effects']) or set(entries) != {key(e.binding) for e in self.effects}:
            raise ValueError(f'Saved {self.kind} bindings do not match loaded scene')
        for effect in self.effects:
            data = entries[key(effect.binding)]
            if callable(getattr(effect, 'restore', None)):
                effect.restore(data)
                continue
            effect.state.restore(data['state'])
            effect.events = deepcopy(data.get('events', []))
            effect.update(0)
        if self.effects: self.last_sim_time = float(self.og.sim.current_time)

    def close(self):
        if self.closed: return
        if self.registered:
            if self.og.sim._non_physics_step is not self.step_hook:
                raise RuntimeError(f'{self.kind} update hook changed; close outer hooks first')
            self.og.sim._non_physics_step = self.previous_update
            self.registered = False
        if self.bindings:
            with edit_visual_usd(self.og.sim): self.og.sim.stage.RemovePrim(self.root)
        self.closed = True


def restore_effect_manager(manager, saved):
    try:
        if saved is not None: manager.restore(saved)
    except Exception:
        manager.close()
        raise
    return manager
