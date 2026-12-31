"""Reusable immersion-triggered electrical incident proxy, independent of teleop.

Water is a volume inferred from the hollow basin and its visual surface. This is
an incident/visual model, not a voltage, current, conductivity or shock solver.
"""
import math
from copy import deepcopy

from .fire_effects import edit_visual_usd


def compile_electrical_bindings(resolved):
    result = []
    for basin in resolved.get('electrical_hazard', {}).get('basins', []):
        for appliance in basin['appliance_ids']:
            result.append(dict(sink_id=basin['sink_id'], water_id=basin['water_id'],
                               appliance_id=appliance, model='immersion_proxy_v1',
                               initial_powered=True, contact_delay_s=.08))
    return result


def bind_profiled_appliances(resolved):
    """Make reviewed manipulation targets powered members of their bound basin."""
    profiles = resolved.get('electrical_manipulation_profiles', {})
    basins = resolved.get('electrical_hazard', {}).get('basins', [])
    effects = resolved.setdefault('electrical_effects', compile_electrical_bindings(resolved))
    for target, profile in profiles.items():
        if profile.get('target_object_id') != target:
            raise ValueError('Electrical manipulation profile target mismatch: ' + target)
        matches = [basin for basin in basins
                   if basin.get('sink_id') == profile.get('sink_id')
                   and basin.get('water_id') == profile.get('water_id')]
        if len(matches) != 1:
            raise ValueError('Electrical manipulation profile basin mismatch: ' + target)
        basin = matches[0]
        basin['appliance_ids'] = sorted(set(basin.get('appliance_ids', [])) | {target})
        key = (basin['sink_id'], basin['water_id'], target)
        if not any((effect.get('sink_id'), effect.get('water_id'), effect.get('appliance_id')) == key
                   for effect in effects):
            effects.append(dict(sink_id=key[0], water_id=key[1], appliance_id=target,
                                model='immersion_proxy_v1', initial_powered=True,
                                contact_delay_s=.08))


def prepare_electrical_interaction(resolved):
    """Apply task physics, including old resolved scenes compiled before this feature."""
    bind_profiled_appliances(resolved)
    bindings = resolved.setdefault('electrical_effects', compile_electrical_bindings(resolved))
    if not bindings:
        return
    logical = {obj['id']: obj for obj in resolved['objects']}
    configs = {obj['name']: obj for obj in resolved['omnigibson_config']['objects']}
    for binding in bindings:
        appliance = logical[binding['appliance_id']]
        appliance.update(fixed_base=False, visual_only=False)
        configs[appliance['id']].update(fixed_base=False, visual_only=False)
        # Decorations follow the dynamic root; they are not separate rigid bodies.
        for name in appliance.get('engine_objects', []):
            if name != appliance['id']:
                configs[name].update(fixed_base=True, visual_only=True)
        sink = logical[binding['sink_id']]
        for name in sink.get('engine_objects', [sink['id']]):
            configs[name].update(fixed_base=True, visual_only=False)
    resolved['electrical_hazard']['effect_model'] = 'immersion_proxy_v1'


def immersion_geometry(appliance_bounds, sink_bounds, water_bounds, wall_m=.012):
    """Require positive 3D overlap with filled interior, not just the water plane.

    Runtime reads the current world AABBs. Boundary touching and passing above
    water do not count. AABB overlap is a conservative proxy for rotated meshes.
    """
    low = [sink_bounds[0][0]+wall_m, sink_bounds[0][1]+wall_m,
           sink_bounds[0][2]+wall_m]
    high = [sink_bounds[1][0]-wall_m, sink_bounds[1][1]-wall_m, water_bounds[1][2]]
    overlap_low = [max(low[i], appliance_bounds[0][i]) for i in range(3)]
    overlap_high = [min(high[i], appliance_bounds[1][i]) for i in range(3)]
    overlap = [max(0., overlap_high[i]-overlap_low[i]) for i in range(3)]
    wet = min(overlap) > .001
    point = [(overlap_low[i]+overlap_high[i])/2 for i in range(3)]
    point[2] = min(high[2], appliance_bounds[1][2])+.004
    # Put the flash just outside an exposed appliance face. An interior point
    # would hide the arcs and light inside the opaque appliance body.
    if wet:
        for axis, face, offset in ((1,0,-.004), (1,1,.004), (0,0,-.004), (0,1,.004)):
            coordinate = appliance_bounds[face][axis]+offset
            if low[axis] < coordinate < high[axis]:
                point[axis] = coordinate
                break
        else:
            point[2] = appliance_bounds[1][2]+.004
    return dict(in_water=wet, overlap_m=overlap, point_m=point,
                water_surface_z_m=high[2])


class ElectricalState:
    def __init__(self, powered=True, delay=.08):
        self.powered = bool(powered)
        self.delay = delay
        self.time = self.contact_time = self.incident_time = 0.
        self.wet = self.in_water = self.triggered = self.hazard_active = False
        self.stage = 'idle'

    def advance(self, dt, in_water):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError('Electrical dt must be finite and nonnegative')
        self.time += dt
        self.in_water = bool(in_water)
        self.contact_time = self.contact_time+dt if self.in_water else 0.
        if self.contact_time >= self.delay and self.in_water:
            self.wet = True
        self.hazard_active = self.wet and self.powered
        if self.hazard_active:
            self.triggered = True
            self.incident_time += dt
        self.stage = ('short_circuit' if self.hazard_active and self.in_water else
                      'wet_appliance' if self.hazard_active else
                      'disconnected' if self.wet else 'idle')

    def dump(self):
        return deepcopy(vars(self))

    def restore(self, data):
        if set(data) != set(vars(self)):
            raise ValueError('Invalid electrical state fields')
        for key in ('powered', 'wet', 'in_water', 'triggered', 'hazard_active'):
            if type(data[key]) is not bool:
                raise ValueError(f'Invalid electrical state {key}')
        for key in ('time', 'contact_time', 'incident_time', 'delay'):
            if not isinstance(data[key], (int, float)) or not math.isfinite(data[key]) or data[key] < 0:
                raise ValueError(f'Invalid electrical state {key}')
        if data['stage'] not in ('idle', 'short_circuit', 'wet_appliance', 'disconnected'):
            raise ValueError('Invalid electrical stage')
        if data['hazard_active'] != (data['wet'] and data['powered']):
            raise ValueError('Inconsistent electrical hazard state')
        self.__dict__.update(deepcopy(data))


class ElectricalEffect:
    def __init__(self, og, env, resolved, binding, root):
        import omnigibson.lazy as lazy
        self.og, self.pxr, self.stage = og, lazy.pxr, og.sim.stage
        self.binding, self.root = binding, root
        self.state = ElectricalState(binding.get('initial_powered', True), binding.get('contact_delay_s', .08))
        self.events = []
        self.logical = {obj['id']: obj for obj in resolved['objects']}
        self.objects = {}
        for key in ('sink_id', 'water_id', 'appliance_id'):
            identifier = binding[key]
            for name in self.logical[identifier].get('engine_objects', [identifier]):
                obj = env.scene.object_registry('name', name)
                if obj is None:
                    raise ValueError(f'Electrical effect object missing: {name}')
                self.objects[name] = obj
        # Record decorative transforms relative to the appliance, not world axes.
        from omnigibson.utils.transform_utils import relative_pose_transform
        appliance = self.objects[binding['appliance_id']]
        parent_pose = appliance.get_position_orientation()
        self.parts = []
        for name in self.logical[binding['appliance_id']].get('engine_objects', []):
            if name != binding['appliance_id']:
                part = self.objects[name]
                offset = relative_pose_transform(*part.get_position_orientation(), *parent_pose)
                self.parts.append((part, offset))
        P = self.pxr
        with edit_visual_usd(og.sim):
            P.UsdGeom.Xform.Define(self.stage, root)
            mat = P.UsdShade.Material.Define(self.stage, root+'/Looks/arc')
            shader = P.UsdShade.Shader.Define(self.stage, root+'/Looks/arc/Shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', P.Sdf.ValueTypeNames.Color3f).Set((.02,.65,1.))
            shader.CreateInput('emissiveColor', P.Sdf.ValueTypeNames.Color3f).Set((.15,8.,16.))
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            spark_mat = P.UsdShade.Material.Define(self.stage, root+'/Looks/spark')
            spark_shader = P.UsdShade.Shader.Define(self.stage, root+'/Looks/spark/Shader')
            spark_shader.CreateIdAttr('UsdPreviewSurface')
            spark_shader.CreateInput('diffuseColor', P.Sdf.ValueTypeNames.Color3f).Set((1.,.32,.01))
            spark_shader.CreateInput('emissiveColor', P.Sdf.ValueTypeNames.Color3f).Set((16.,4.,.05))
            spark_mat.CreateSurfaceOutput().ConnectToSource(spark_shader.ConnectableAPI(), 'surface')
            self.arcs = []
            for i in range(12):
                curve = P.UsdGeom.BasisCurves.Define(self.stage, root+f'/arc_{i}')
                curve.CreateTypeAttr('linear')
                curve.CreateCurveVertexCountsAttr([7])
                curve.CreateWidthsAttr([.006])
                curve.SetWidthsInterpolation('constant')
                curve.CreateWrapAttr('nonperiodic')
                P.UsdShade.MaterialBindingAPI.Apply(curve.GetPrim()).Bind(mat)
                self.arcs.append(curve)
            self.sparks = []
            for i in range(32):
                spark = P.UsdGeom.Sphere.Define(self.stage, root+f'/spark_{i}')
                spark.CreateRadiusAttr(.0045)
                P.UsdShade.MaterialBindingAPI.Apply(spark.GetPrim()).Bind(spark_mat)
                self.sparks.append((spark, spark.AddTranslateOp(), spark.AddScaleOp()))
            self.light = P.UsdLux.SphereLight.Define(self.stage, root+'/flash')
            self.light_visibility = P.UsdGeom.Imageable(self.light.GetPrim()).CreateVisibilityAttr()
            self.light.CreateColorAttr((.03,.65,1.))
            self.light.CreateRadiusAttr(.04)
            self.light_position = self.light.AddTranslateOp()
        self.update(0)

    def bounds(self, identifier):
        from .physical_evidence import rendered_logical_bounds
        logical = self.logical[identifier]
        by_name = {name: [value.cpu().tolist() for value in self.objects[name].aabb]
                   for name in logical.get('engine_objects', [identifier])}
        return rendered_logical_bounds(logical, by_name)

    def update(self, dt):
        from omnigibson.utils.transform_utils import pose_transform
        appliance = self.objects[self.binding['appliance_id']]
        for part, offset in self.parts:
            part.set_position_orientation(*pose_transform(*appliance.get_position_orientation(), *offset))
        geometry = immersion_geometry(*(self.bounds(self.binding[key])
                                        for key in ('appliance_id', 'sink_id', 'water_id')))
        previous = self.state.stage
        self.state.advance(dt, geometry['in_water'])
        if not self.events or previous != self.state.stage:
            self.events.append(dict(time_s=self.state.time, stage=self.state.stage,
                                    powered=self.state.powered, in_water=self.state.in_water))
        self.geometry = geometry
        t = self.state.incident_time
        # A sustained, rapidly pulsing discharge remains legible in wide views.
        visible = self.state.hazard_active and (t < 1.2 or t % .45 < .36)
        appliance_bounds = self.bounds(self.binding['appliance_id'])
        center = geometry['point_m'] if self.state.in_water else [
            (appliance_bounds[0][0]+appliance_bounds[1][0])/2,
            (appliance_bounds[0][1]+appliance_bounds[1][1])/2,
            appliance_bounds[1][2]+.004]
        with edit_visual_usd(self.og.sim):
            self.light_position.Set(tuple(center))
            self.light.CreateIntensityAttr(650. if visible else 0.)
            # Zero intensity does not hide the light's visible sphere geometry.
            self.light_visibility.Set('inherited' if visible else 'invisible')
            for i, curve in enumerate(self.arcs):
                (curve.MakeVisible if visible else curve.MakeInvisible)()
                angle = i*math.tau/len(self.arcs)+.15*math.sin(t*31)
                points = []
                for j in range(7):
                    radius = (.20+.04*math.sin(i*2.4))*j/6
                    jitter = .022*math.sin(t*57+i*3+j*7) if j not in (0,6) else 0.
                    points.append((center[0]+radius*math.cos(angle)+jitter,
                                   center[1]+radius*math.sin(angle)-jitter,
                                   center[2]+.10*math.sin(j*math.pi/6)+abs(jitter)))
                curve.CreatePointsAttr(points)
            for i, (spark, position, scale) in enumerate(self.sparks):
                (spark.MakeVisible if visible else spark.MakeInvisible)()
                phase = (t*2+i/len(self.sparks))%1
                angle = i*2.4
                position.Set((center[0]+.28*phase*math.cos(angle),
                              center[1]+.28*phase*math.sin(angle),
                              center[2]+.42*phase-.28*phase*phase))
                scale.Set((1.,1.,3.))

    def report(self):
        return {**self.binding, 'state': self.state.dump(), 'contact': deepcopy(self.geometry),
                'events': deepcopy(self.events), 'electrical_solver': False,
                'pixel_visibility_verified': False, 'contact_method': 'world_aabb_filled_basin_proxy'}


from .scene_effects import SceneEffects, restore_effect_manager


class ElectricalEffects(SceneEffects):
    """Automatic env.step()/sim.step() effects, outside PhysX's USD edit guard."""
    def __init__(self, og, env, resolved):
        super().__init__(og, env, resolved,
                         resolved.get('electrical_effects', compile_electrical_bindings(resolved)),
                         ElectricalEffect, 'Electrical', ('appliance_id','sink_id','water_id'))

    def set_powered(self, appliance_id, powered):
        """Explicit simulated disconnect; a drawn cable is not a circuit solver."""
        if type(powered) is not bool:
            raise ValueError('powered must be boolean')
        found = False
        for effect in self.effects:
            if effect.binding['appliance_id'] == appliance_id:
                effect.state.powered = powered
                effect.update(0)
                found = True
        if not found:
            raise KeyError(appliance_id)


def bind_electrical_effects(og, env, resolved, saved=None):
    """Bind after physics restoration. Prepare task physics BEFORE env creation."""
    return restore_effect_manager(ElectricalEffects(og, env, resolved), saved)
