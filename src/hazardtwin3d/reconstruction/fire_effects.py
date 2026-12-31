"""Reusable kitchen_9079 fire visuals, driven by existing passive stove valves.

Thermal stages are deterministic proxies, not CFD or combustion chemistry.
USD decoration is reconstructed by bind_fire_effects; JSON stores thermal state.
"""
import math
from copy import deepcopy
from contextlib import contextmanager


@contextmanager
def edit_visual_usd(sim):
    """Use the Fabric guard when available; old OG supports direct USD edits.

    Reuse an active guard because newer versions forbid nested contexts.
    Synchronization errors propagate; no simulator monkey-patching.
    """
    edit = getattr(sim, 'editing_usd', None)
    if callable(edit) and not getattr(sim, '_editing_usd', False):
        with edit():
            yield
    else:
        yield


def compile_fire_bindings(objects, relations, catalog):
    categories = {key: catalog[obj['asset_ref']]['category'] for key, obj in objects.items()}
    result = []
    for stove in sorted(key for key, cat in categories.items() if cat == 'stove'):
        pots = sorted(r['subject'] for r in relations if r['predicate'] == 'supported_by'
                      and r['object'] == stove and categories.get(r['subject']) in
                      {'pot','pan','frying_pan','wok','saucepan','saucepot','stockpot'})
        # The stove's existing valve drives each pot's independent thermal proxy.
        for pot in pots or [None]:
            oils = sorted(r['subject'] for r in relations if r['predicate'] == 'contained_in'
                          and r['object'] == pot and categories.get(r['subject']) in ('cooking_oil', 'oil'))
            if len(oils) > 1:
                raise ValueError(f'Fire binding for {pot} has multiple oil objects')
            result.append({'stove_id': stove, 'pot_id': pot, 'oil_id': oils[0] if oils else None,
                           'thermal_model': 'kitchen_9079_proxy_v1', 'initial_level': 0.0})
    return result


class ThermalState:
    def __init__(self):
        self.temperature = 20.0
        self.spill_time = self.fire_time = self.time = 0.0
        self.boil = self.spill = self.fire = 0.0
        self.stage = 'idle'

    def advance(self, dt, level, has_oil=True):
        if not math.isfinite(dt) or dt < 0 or not math.isfinite(level) or not 0 <= level <= 1:
            raise ValueError('Fire dt/level must be finite, dt >= 0 and level in [0,1]')
        self.time += dt
        if not has_oil:
            self.stage = 'heating' if level else 'idle'
            return
        self.temperature = self.temperature + 42 * level * dt if level else max(20, self.temperature - 8 * dt)
        clamp = lambda v: max(0.0, min(1.0, v))
        self.boil = clamp((self.temperature - 155) / 25)
        if self.boil > .8 and level >= .65:
            self.spill_time += dt
        elif level < .15:
            self.spill_time = max(0, self.spill_time - .35 * dt)
        self.spill = clamp((self.spill_time - .35) / .8)
        if self.spill > .8 and level > 0:
            self.fire_time += dt
        elif level == 0:
            self.fire_time = max(0, self.fire_time - .18 * dt)
        self.fire = clamp((self.fire_time - .25) / .55)
        self.stage = ('fire' if self.fire else 'spill' if self.spill else 'boiling'
                      if self.boil > .8 else 'heating' if level else 'idle')

    def dump(self):
        return deepcopy(vars(self))

    def restore(self, data):
        for key in vars(self):
            if key not in data:
                raise ValueError(f'Missing fire state field {key}')
            if key != 'stage' and (not isinstance(data[key], (int, float)) or not math.isfinite(data[key]) or data[key] < 0):
                raise ValueError(f'Invalid fire state field {key}')
        if data['stage'] not in ('idle', 'heating', 'boiling', 'spill', 'fire'):
            raise ValueError('Invalid fire stage')
        self.__dict__.update({key: data[key] for key in vars(self)})


def effect_geometry(stove_bounds, pot_bounds=None, oil_bounds=None):
    low, high = pot_bounds or stove_bounds
    radius = max(.015, min(high[0] - low[0], high[1] - low[1]) * .24)
    return {'center': [(low[0]+high[0])/2, (low[1]+high[1])/2], 'radius': radius,
            'burner_z': low[2] - .006 if pot_bounds else high[2] + .006,
            'oil_z': oil_bounds[1][2] if oil_bounds else high[2], 'scale': radius / .077}


class FireEffect:
    def __init__(self, og, env, binding, control, knob, toggle, layer):
        import omnigibson.lazy as lazy
        self.og, self.pxr, self.stage = og, lazy.pxr, og.sim.stage
        self.binding, self.control, self.knob, self.toggle = binding, control, knob, toggle
        self.objects = {key: env.scene.object_registry('name', binding[key]) if binding[key] else None
                        for key in ('stove_id', 'pot_id', 'oil_id')}
        self.root = f"/World/DigitalCousinsFire/effect_{layer}"
        self.thermal = ThermalState()
        self.events, self.blobs = [], {}
        self.flow = None
        self.flow_error = None
        self.level = 0.0
        with edit_visual_usd(og.sim):
            self.pxr.UsdGeom.Xform.Define(self.stage, self.root)
            for name, color, emission, opacity in (
                ('gas_blue', (.015,.10,.85), (.025,.3,3.), .72),
                ('flame_outer', (1.,.10,.005), (1.,.025,.001), .82),
                ('flame_inner', (1.,.72,.025), (1.,.30,.005), .88),
                ('smoke_puff', (.075,.085,.082), (.006,.007,.006), .42),
                ('bubble', (.28,.18,.025), None, 1.), ('oil_effect', (.19,.115,.008), None, 1.)):
                self.material(name, color, .2 if name != 'smoke_puff' else .92, 0, emission, opacity)
            for kind, count in (('burner',24), ('pan',10), ('smoke',8), ('bubble',12), ('spill',10)):
                for i in range(count):
                    sphere = self.pxr.UsdGeom.Sphere.Define(self.stage, f'{self.root}/{kind}_{i}')
                    sphere.CreateRadiusAttr(1.)
                    self.bind(sphere.GetPrim(), {'burner':'gas_blue', 'pan':'flame_inner' if i%3==0 else 'flame_outer',
                                               'smoke':'smoke_puff', 'bubble':'bubble', 'spill':'oil_effect'}[kind])
                    self.blobs[kind,i] = (sphere, sphere.AddTranslateOp(), sphere.AddScaleOp())
            self.light = self.pxr.UsdLux.SphereLight.Define(self.stage, f'{self.root}/burner_light')
            self.light.CreateColorAttr((.05,.24,1.))
            self.light.CreateRadiusAttr(.002)
            self.light_position = self.light.AddTranslateOp()
        # Reuse native emitter authoring without replacing an existing OnFire state.
        oil = self.objects['oil_id']
        if oil is not None:
            from omnigibson.object_states import OnFire
            from omnigibson.utils.constants import EmitterType
            from types import SimpleNamespace
            old_states = oil._states
            if oil._states is None:
                oil._states = {}
            temporary = OnFire not in oil._states
            try:
                if temporary:
                    oil._states[OnFire] = SimpleNamespace(link=oil.root_link, stateful=False)
                if EmitterType.FIRE not in oil._emitters:
                    oil._create_emitter_apis(EmitterType.FIRE)
                self.flow = oil._emitters[EmitterType.FIRE]
                with edit_visual_usd(og.sim):
                    self._configure_native_flow(self.flow, blue=False, smoke=True)
            except Exception as error:
                self.flow = None
                self.flow_error = str(error)
            finally:
                if temporary:
                    oil._states.pop(OnFire, None)
                if old_states is None:
                    oil._states = None
        self.update(0)

    def update(self, dt):
        self.level = max(0., min(1., math.degrees(float(self.knob.get_joint_positions()[0])) / self.control['joint_limits_deg'][1])) if self.toggle.get_value() else 0.
        self.thermal.advance(dt, self.level, self.objects['oil_id'] is not None)
        if not self.events or self.events[-1]['stage'] != self.thermal.stage or self.events[-1]['gas_on'] != bool(self.level):
            self.events.append({'time_s': self.thermal.time, 'stage': self.thermal.stage,
                                'gas_on': bool(self.level), 'level': self.level, 'temperature_c': self.thermal.temperature})
        bounds = lambda obj: [v.cpu().tolist() for v in obj.aabb] if obj is not None else None
        geometry = effect_geometry(*(bounds(self.objects[key]) for key in ('stove_id','pot_id','oil_id')))
        x,y = geometry['center']; r=geometry['radius']; scale=geometry['scale']; t=self.thermal.time
        with edit_visual_usd(self.og.sim):
            self.light_position.Set((x,y,geometry['burner_z']))
            self.light.CreateIntensityAttr(30 * self.level)
            for (kind,i),(sphere,translate,size) in self.blobs.items():
                pulse=.82+.18*math.sin(t*19+i*1.7)
                angle=2*math.pi*i / {'burner':24,'pan':10,'smoke':8,'bubble':12,'spill':10}[kind]
                visible={'burner':self.level>.01,'pan':self.thermal.fire>.01,'smoke':self.thermal.fire>.01,
                         'bubble':self.thermal.boil>.01,'spill':self.thermal.spill>.01}[kind]
                (sphere.MakeVisible if visible else sphere.MakeInvisible)()
                if kind=='burner':
                    pos=(x+r*math.cos(angle),y+r*math.sin(angle),geometry['burner_z'])
                    dims=(.0035*scale,.0035*scale,.005*scale*(.35+.65*self.level)*pulse)
                elif kind=='pan':
                    pos=(x+r*math.cos(angle),y+r*math.sin(angle),geometry['oil_z']+.08*scale)
                    dims=(.026*scale,.026*scale,(.11+.035*(i%4))*scale*(.7+.6*self.thermal.fire)*pulse)
                elif kind=='smoke':
                    pos=(x+.018*scale*math.sin(t+i),y+.018*scale*math.cos(t+i),geometry['oil_z']+(.24+.095*i)*scale)
                    dims=tuple(v*scale for v in (.08+.012*i,.075+.01*i,.06+.013*i))
                elif kind=='bubble':
                    pos=(x+r*math.cos(angle),y+r*math.sin(angle),geometry['oil_z'])
                    dims=(.003*scale*pulse,)*3
                else:
                    pos=(x+2.5*r*math.cos(angle),y+2.5*r*math.sin(angle),geometry['burner_z'])
                    dims=(.014*scale*self.thermal.spill,.014*scale*self.thermal.spill,.006*scale)
                translate.Set(pos); size.Set(dims)
            if self.flow:
                emitter=self.flow['emitter']; fire=self.thermal.fire
                for name,value in (('enabled',fire>.01),('fuel',.95*fire),('temperature',.65+2.6*fire),
                                   ('smoke',.2+.8*fire),('velocity',(0.,0.,.12+.24*fire))):
                    emitter.GetAttribute(name).Set(value)

    def report(self):
        return {**self.binding, 'level':self.level, 'thermal':self.thermal.dump(),
                'flow_authored':self.flow is not None, 'flow_render_verified':False,
                'flow_error':self.flow_error, 'events':deepcopy(self.events)}

    def _configure_native_flow(self, info, blue, smoke):
        """Tune a native Flow emitter for burner fire or oil fire."""
        V = self.pxr.Sdf.ValueTypeNames
        emitter = info['emitter']
        emitter.GetAttribute('enabled').Set(False)
        emitter.GetAttribute('fuel').Set(0.0)
        emitter.GetAttribute('smoke').Set(0.0)
        emitter.GetAttribute('temperature').Set(1.0)
        emitter.GetAttribute('velocity').Set((0.0, 0.0, .06 if not smoke else .18))
        if blue:
            points = [self.pxr.Gf.Vec4f(.005, .01, .02, .01),
                      self.pxr.Gf.Vec4f(.01, .08, 1.5, .35),
                      self.pxr.Gf.Vec4f(.15, 1.5, 12.0, .72),
                      self.pxr.Gf.Vec4f(8.0, 18.0, 45.0, .9)]
        else:
            points = [self.pxr.Gf.Vec4f(.015, .018, .015, .01),
                      self.pxr.Gf.Vec4f(.035, .035, .035, .45),
                      self.pxr.Gf.Vec4f(1.0, .10, .01, .8),
                      self.pxr.Gf.Vec4f(14.0, 3.0, .12, .8),
                      self.pxr.Gf.Vec4f(78.0, 39.0, 6.0, .7)]
        colormap = self.stage.GetPrimAtPath(info['mesh'].prim_path + '/flowOffscreen/colormap')
        colormap.CreateAttribute('rgbaPoints', V.Float4Array, False).Set(points)
        colormap.CreateAttribute('xPoints', V.FloatArray, False).Set(
            [0.0, .08, .35, 1.0] if blue else [0.0, .08, .35, .7, 1.0])
        if smoke:
            advection = self.stage.GetPrimAtPath(
                info['mesh'].prim_path + '/flowSimulate/advection')
            advection.GetAttribute('smokePerBurn').Set(3.5)
            advection.GetAttribute('buoyancyPerTemp').Set(6.0)

    def material(self,name,color,roughness,metallic,emission=None,opacity=1.0):
        P=self.pxr
        mat=P.UsdShade.Material.Define(self.stage,f'{self.root}/Looks/{name}')
        shader=P.UsdShade.Shader.Define(self.stage,f'{mat.GetPath()}/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        for key,value,typ in [('diffuseColor',color,P.Sdf.ValueTypeNames.Color3f),
                               ('roughness',roughness,P.Sdf.ValueTypeNames.Float),
                               ('metallic',metallic,P.Sdf.ValueTypeNames.Float)]:
            shader.CreateInput(key,typ).Set(value)
        if emission:
            shader.CreateInput('emissiveColor',P.Sdf.ValueTypeNames.Color3f).Set(emission)
        if opacity < 1.0:
            shader.CreateInput('opacity', P.Sdf.ValueTypeNames.Float).Set(opacity)
        if name == 'smoke_puff':
            shader.CreateInput('specularColor', P.Sdf.ValueTypeNames.Color3f).Set((0.0, 0.0, 0.0))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')

    def bind(self,prim,name):
        self.pxr.UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            self.pxr.UsdShade.Material.Get(self.stage,f'{self.root}/Looks/{name}'))


class FireEffects:
    """Bind updates to the existing stove-state lifecycle; close before env teardown."""
    def __init__(self, og, env, resolved, stove_bindings):
        self.og, self.effects, self.hooks = og, [], []
        bindings = {}
        for item in resolved.get('fire_effects', []):
            bindings.setdefault(item['stove_id'], []).append(item)
        for control, knob, state in stove_bindings:
            if control['stove_id'] not in bindings:
                continue
            effects = []
            for binding in bindings[control['stove_id']]:
                effect = FireEffect(og, env, binding, control, knob, state, len(self.effects))
                effects.append(effect)
                self.effects.append(effect)
            previous = state._update
            def update(previous=previous, effects=effects):
                previous()
                dt = float(og.sim.get_sim_step_dt())
                for effect in effects:
                    effect.update(dt)
            state._update = update
            self.hooks.append((state, previous))

    def dump(self):
        return {'version':1, 'effects':[effect.report() for effect in self.effects]}

    def restore(self, saved):
        if saved.get('version') != 1:
            raise ValueError('Unsupported fire state version')
        key = lambda item: (item['stove_id'], item['pot_id'], item['oil_id'])
        entries = {key(item): item for item in saved['effects']}
        if len(entries) != len(saved['effects']) or set(entries) != {key(effect.binding) for effect in self.effects}:
            raise ValueError('Saved fire bindings do not match loaded scene')
        for effect in self.effects:
            data=entries[key(effect.binding)]
            effect.thermal.restore(data['thermal'])
            effect.events=deepcopy(data.get('events',[]))
            effect.update(0)

    def close(self):
        for state, previous in self.hooks:
            state._update = previous
        self.hooks.clear()

    def preview(self, output_dir, on_fire=None):
        """Isolated joint-driven demonstration, restoring physics and thermal state."""
        import torch
        import imageio.v2 as imageio
        from .io import write_json
        saved_sim, saved_fire = self.og.sim.dump_state(), self.dump()
        records=[]
        try:
            for label, degrees, steps in (('flame_on',75,8),('fire',75,420),('flame_off',0,8)):
                for _ in range(steps):
                    for effect in self.effects:
                        effect.knob.set_joint_positions(torch.tensor([math.radians(degrees)]))
                        effect.knob.set_joint_velocities(torch.zeros(1))
                    self.og.sim.step()
                if any((effect.level <= 0 if degrees else effect.level != 0) for effect in self.effects):
                    raise RuntimeError(f'Fire demonstration valve mismatch at {label}')
                if label == 'fire' and any(effect.objects['oil_id'] is not None and effect.thermal.fire <= 0 for effect in self.effects):
                    raise RuntimeError('Oil-fire demonstration did not reach the fire phase')
                self.og.sim.render()
                image=self.og.sim.viewer_camera.get_obs()[0]['rgb'][...,:3].cpu().numpy()
                imageio.imwrite(output_dir / f'{label}.png', image)
                records.append({'snapshot':label, 'valve_response_verified':True,
                                'pixel_visibility_verified':False, **self.dump()})
                if label == 'fire' and on_fire is not None:
                    on_fire()
            write_json(output_dir / 'fire_preview.json', {'model':'deterministic_proxy', 'snapshots':records})
        finally:
            self.og.sim.load_state(saved_sim)
            self.restore(saved_fire)
            self.og.sim.render()


def bind_fire_effects(og, env, resolved, stove_bindings, saved=None):
    """Call after bind_stove_controls on every load; restore physics before thermal JSON."""
    manager=FireEffects(og, env, resolved, stove_bindings)
    if saved is not None:
        manager.restore(saved)
    return manager
