"""Native valve-angle driven stream, volume accumulation and overflow visual proxy."""
import math
from copy import deepcopy
from .stove_controls import valve_state
from .scene_effects import SceneEffects, restore_effect_manager
from .fire_effects import edit_visual_usd
from .water_geometry import spill_mesh, puddle_mesh, choose_spill_side


class WaterState:
    def __init__(self, capacity_l, initial_water_l, max_flow_lps=.20, on_angle_deg=30, off_angle_deg=10, on_angle_strict=False):
        if not all(math.isfinite(v) for v in (capacity_l,initial_water_l,max_flow_lps)) or capacity_l<=0 or not 0<=initial_water_l<=capacity_l or max_flow_lps<=0:
            raise ValueError('Invalid water volume/flow settings')
        self.capacity_l, self.water_l, self.max_flow_lps = capacity_l, initial_water_l, max_flow_lps
        self.initial_water_l = initial_water_l
        self.on_angle_deg, self.off_angle_deg, self.on_angle_strict = on_angle_deg, off_angle_deg, on_angle_strict
        self.time = self.inflow_l = self.spilled_l = self.flow_lps = self.angle_deg = 0.
        self.open = self.overflowing = self.triggered = False
        self.stage = 'closed'

    def advance(self, dt, angle_rad):
        if not math.isfinite(dt) or dt<0 or not math.isfinite(angle_rad):
            raise ValueError('Water dt/angle must be finite and dt nonnegative')
        self.time += dt
        self.angle_deg = math.degrees(angle_rad)
        self.open = valve_state(angle_rad, self.open, self.on_angle_deg, self.off_angle_deg, self.on_angle_strict)
        self.flow_lps = self.max_flow_lps*max(0.,min(1.,self.angle_deg/90)) if self.open else 0.
        incoming = self.flow_lps*dt
        self.inflow_l += incoming
        spill = max(0.,self.water_l+incoming-self.capacity_l)
        self.water_l = min(self.capacity_l,self.water_l+incoming)
        self.spilled_l += spill
        self.triggered = self.triggered or spill>0
        self.overflowing = self.flow_lps>0 and self.water_l>=self.capacity_l-1e-9
        self.stage = 'overflowing' if self.overflowing else 'flowing' if self.open else 'closed_after_overflow' if self.triggered else 'closed'

    def dump(self): return deepcopy(vars(self))

    def restore(self, data):
        if set(data)!=set(vars(self)): raise ValueError('Invalid water state fields')
        for k in ('capacity_l','initial_water_l','max_flow_lps','on_angle_deg','off_angle_deg','on_angle_strict'):
            if data[k]!=getattr(self,k): raise ValueError('Saved water settings do not match binding')
        for k,v in data.items():
            if k in ('open','overflowing','triggered','on_angle_strict'):
                if type(v) is not bool: raise ValueError('Invalid water boolean')
            elif k!='stage' and (type(v) not in (int,float) or not math.isfinite(v) or (k!='angle_deg' and v<0)):
                raise ValueError('Invalid water state number')
        if data['water_l']>data['capacity_l'] or data['stage'] not in ('closed','flowing','overflowing','closed_after_overflow'):
            raise ValueError('Invalid water state volume/stage')
        if data['overflowing'] and (not data['open'] or data['water_l']<data['capacity_l']-1e-9):
            raise ValueError('Inconsistent water overflow state')
        if abs(data['water_l']+data['spilled_l']-data['initial_water_l']-data['inflow_l'])>1e-6:
            raise ValueError('Saved water volume does not conserve incoming water')
        self.__dict__.update(deepcopy(data))


class WaterEffect:
    def __init__(self, og, env, resolved, binding, root):
        import omnigibson.lazy as lazy
        self.og, self.pxr, self.stage, self.binding, self.root = og,lazy.pxr,og.sim.stage,binding,root
        self.state = WaterState(binding['capacity_l'], binding['initial_water_l'], binding['max_flow_lps'],
                                binding.get('on_angle_deg', 30), binding.get('off_angle_deg', 10),
                                binding.get('on_angle_strict', False))
        self.events = []
        self.handle = env.scene.object_registry('name',binding['handle_id'])
        self.faucet = env.scene.object_registry('name',binding['faucet_id'])
        self.water = env.scene.object_registry('name',binding['water_id'])
        self.sink = env.scene.object_registry('name',binding['sink_id'])
        if any(o is None for o in (self.handle,self.faucet,self.water,self.sink)) or self.handle.n_joints!=1:
            raise ValueError('Water effect requires loaded sink, water, faucet and a native handle joint')
        self.logical = {o['id']:o for o in resolved['objects']}
        faucet = self.logical[binding['faucet_id']]
        yaw = 2*math.atan2(faucet['orientation_xyzw'][2],faucet['orientation_xyzw'][3])
        delta = [binding['outlet_position_m'][i]-faucet['position_m'][i] for i in range(3)]
        self.outlet_local = [delta[0]*math.cos(yaw)+delta[1]*math.sin(yaw),-delta[0]*math.sin(yaw)+delta[1]*math.cos(yaw),delta[2]]
        self.floor = next((env.scene.object_registry('name',o['id']) for o in resolved['objects']
                          if o.get('semantic_category')=='floor' or o['asset_ref']=='floor_cube'),None)
        self.initial_surface = float(self.water.aabb[1][2])
        self.initial_water_position = self.water.get_position_orientation()[0].clone()
        self.initial_sink_position = self.sink.get_position_orientation()[0].clone()
        # Existing saved scenes need no recompilation: infer their rectangle/oval
        # and use the loaded supporting furniture, including repaired native assets.
        self.elliptical = self.logical[binding['water_id']].get('primitive_type') == 'Cylinder'
        categories = {'counter', 'countertop', 'table', 'cabinet', 'lower_cabinet',
                      'upper_cabinet', 'wall', 'robot_pedestal', 'pedestal'}
        self.obstacles = []
        for obj in resolved['objects']:
            if (obj.get('semantic_category') in categories or 'pedestal' in obj['id']) and obj['id'] != binding['sink_id']:
                loaded = env.scene.object_registry('name', obj['id'])
                if loaded is not None:
                    self.obstacles.append((obj, loaded))
        P=self.pxr
        with edit_visual_usd(og.sim):
            P.UsdGeom.Xform.Define(self.stage,root)
            mat=P.UsdShade.Material.Define(self.stage,root+'/Looks/water')
            shader=P.UsdShade.Shader.Define(self.stage,root+'/Looks/water/Shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',P.Sdf.ValueTypeNames.Color3f).Set((.12,.32,.38))
            shader.CreateInput('roughness',P.Sdf.ValueTypeNames.Float).Set(.08)
            shader.CreateInput('opacity',P.Sdf.ValueTypeNames.Float).Set(.42)
            shader.CreateInput('ior',P.Sdf.ValueTypeNames.Float).Set(1.333)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
            self.stream=P.UsdGeom.BasisCurves.Define(self.stage,root+'/stream')
            for curve in (self.stream,):
                curve.CreateTypeAttr('linear');curve.CreateWrapAttr('nonperiodic')
                curve.CreateCurveVertexCountsAttr([3]);curve.CreateWidthsAttr([.008]);curve.SetWidthsInterpolation('constant')
                P.UsdShade.MaterialBindingAPI.Apply(curve.GetPrim()).Bind(mat)
            self.spill=P.UsdGeom.Mesh.Define(self.stage,root+'/spill')
            self.puddle=P.UsdGeom.Mesh.Define(self.stage,root+'/puddle')
            for mesh in (self.spill,self.puddle):
                mesh.CreateSubdivisionSchemeAttr('none')
                mesh.CreateDoubleSidedAttr(True)
                P.UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        self.update(0)

    def update(self,dt):
        previous = self.state.dump()
        self.state.advance(dt,float(self.handle.get_joint_positions()[0]))
        for key,event in (('open','valve_opened'),('triggered','overflow_started')):
            if getattr(self.state,key) and not previous[key]: self.events.append(dict(event=event,time_s=self.state.time))
        if previous['open'] and not self.state.open: self.events.append(dict(event='valve_closed',time_s=self.state.time))
        from omnigibson.utils.transform_utils import quat2mat
        import torch
        position,orientation=self.faucet.get_position_orientation()
        outlet=(position+quat2mat(orientation)@torch.tensor(self.outlet_local,dtype=position.dtype,device=position.device)).cpu().tolist()
        sink=self.logical[self.binding['sink_id']]
        position,orientation=self.sink.get_position_orientation()
        yaw=2*math.atan2(float(orientation[2]),float(orientation[3]))
        cx,cy=float(position[0]),float(position[1])
        clearance=self.binding.get('water_clearance_below_rim_m',.001)
        missing=self.state.capacity_l-self.state.initial_water_l
        fill=1. if missing<=1e-12 else max(0.,min(1.,(self.state.water_l-self.state.initial_water_l)/missing))
        delta=position-self.initial_sink_position
        surface=self.initial_surface+float(delta[2])+clearance*fill
        rim=self.initial_surface+float(delta[2])+clearance
        if hasattr(self.water,'set_position_orientation'):
            water_position=self.initial_water_position+delta
            water_position[2]+=clearance*fill
            self.water.set_position_orientation(water_position,self.water.get_position_orientation()[1])
        floor=float(self.floor.aabb[1][2]) if self.floor else 0.
        boxes=[]
        for obj,loaded in self.obstacles:
            low,high=loaded.aabb
            # Native assets can include an internal axis rotation. Their measured
            # world bounds are safer than combining logical sizes with root yaw.
            boxes.append(dict(center=[float((low[i]+high[i])/2) for i in range(3)],
                              size=[float(high[i]-low[i]) for i in range(3)],yaw=0.,
                              category=obj.get('semantic_category')))
        side,choices=choose_spill_side([cx,cy],sink['size_m'],yaw,rim,boxes)
        angle=yaw+side*math.pi/2
        front=[math.sin(angle),-math.cos(angle)]
        fraction=self.state.flow_lps/self.state.max_flow_lps
        # Keep the landing footprint stable after the valve closes.
        points,counts,indices,landings=spill_mesh([cx,cy],sink['size_m'],yaw,surface,rim,
            fraction if self.state.overflowing else 1.,self.state.time,floor,boxes,self.elliptical,side)
        # Puddle geometry depends on accumulated volume, never on the current
        # valve angle or animation phase; closing must not reshape existing water.
        _,_,_,puddle_landings=spill_mesh([cx,cy],sink['size_m'],yaw,rim,rim,
            1.,0.,floor,boxes,self.elliptical,side)
        puddle=puddle_mesh(puddle_landings,self.state.spilled_l,floor,front,boxes)
        self.geometry_report=dict(version='rim_film_v2',side=side,elliptical=self.elliptical,
            rim_z_m=rim,surface_z_m=surface,landing_bounds_m=[landings[0],landings[-1]],
            spill_vertices=len(points),puddle_triangles=len(puddle[1]),
            side_candidates=choices)
        P=self.pxr
        with edit_visual_usd(self.og.sim):
            for geom,visible in ((self.stream,self.state.flow_lps>0),(self.spill,self.state.overflowing),(self.puddle,self.state.spilled_l>1e-8)):
                geom.CreateVisibilityAttr(P.UsdGeom.Tokens.inherited if visible else P.UsdGeom.Tokens.invisible)
            self.stream.CreatePointsAttr([outlet,[(outlet[i]+[outlet[0],outlet[1],surface][i])/2 for i in range(3)],[outlet[0],outlet[1],surface]])
            self.stream.CreateWidthsAttr([max(.002,.008*math.sqrt(self.state.flow_lps/self.state.max_flow_lps))])
            for mesh,data in ((self.spill,(points,counts,indices)),(self.puddle,puddle)):
                mesh.CreatePointsAttr(data[0])
                mesh.CreateFaceVertexCountsAttr(data[1])
                mesh.CreateFaceVertexIndicesAttr(data[2])

    def report(self):
        # World-space bounds are diagnostics, not persistent water state. PhysX
        # can return sub-micrometre differences after load_state; including those
        # floats in dump() makes an otherwise exact volume/valve restore fail.
        return {**{k:self.binding[k] for k in ('sink_id','water_id','faucet_id','handle_id')},
                'state':self.state.dump(),'events':deepcopy(self.events),'model':self.binding['model'],
                'native_joint_angle_driven':True,'fluid_dynamics_verified':False,
                'visual_geometry':{'version':'rim_film_v2','elliptical':self.elliptical,
                                   'representation':'rim_sheet_and_runoff_mesh'}}


class WaterEffects(SceneEffects):
    def __init__(self,og,env,resolved):
        super().__init__(og,env,resolved,resolved.get('water_effects',[]),WaterEffect,'Water',
                         ('sink_id','water_id','faucet_id','handle_id'))


def bind_water_effects(og,env,resolved,saved=None):
    return restore_effect_manager(WaterEffects(og,env,resolved),saved)
