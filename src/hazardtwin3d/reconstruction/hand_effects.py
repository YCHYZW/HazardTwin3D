"""Passive native-contact injury proxy with bounded, non-graphic red feedback."""
from copy import deepcopy
import math
from .fire_effects import edit_visual_usd
from .scene_effects import SceneEffects,restore_effect_manager
from .hand_geometry import blade_edges


def point_segment_distance(point,a,b):
    delta=[b[i]-a[i] for i in range(3)];den=sum(v*v for v in delta)
    t=max(0.,min(1.,sum((point[i]-a[i])*delta[i] for i in range(3))/den)) if den else 0.
    return math.dist(point,[a[i]+t*delta[i] for i in range(3)])


def blade_contact(local_point,size,tolerance=.008,edges=None):
    return min(point_segment_distance(local_point,a,b) for a,b in (blade_edges(size) if edges is None else edges))<=tolerance


class HandState:
    def __init__(self,min_contact_s=.015,bleeding_duration_s=6.):
        if any(not math.isfinite(v) or v<=0 for v in (min_contact_s,bleeding_duration_s)):
            raise ValueError('Hand timing settings must be finite and positive')
        self.min_contact_s=min_contact_s;self.bleeding_duration_s=bleeding_duration_s
        self.time=0.;self.contact_s=0.;self.triggered=False;self.injury_age_s=0.
        self.hit_local=None;self.normal_local=None

    def advance(self,dt,contact=False,hit_local=None,normal_local=None):
        if not math.isfinite(dt) or dt<0: raise ValueError('Invalid hand effect dt')
        if dt==0: return
        self.time+=dt
        if self.triggered:
            self.injury_age_s+=dt;return
        self.contact_s=self.contact_s+dt if contact else 0.
        if contact and self.contact_s>=self.min_contact_s:
            if not valid_vector(hit_local) or not valid_vector(normal_local) or math.sqrt(sum(v*v for v in normal_local))<.5:
                raise ValueError('Native contact point and normal are required')
            self.hit_local=list(hit_local);self.normal_local=list(normal_local);self.triggered=True

    def dump(self): return deepcopy(vars(self))

    def restore(self,data):
        if set(data)!=set(vars(self)): raise ValueError('Invalid hand state fields')
        if data['min_contact_s']!=self.min_contact_s or data['bleeding_duration_s']!=self.bleeding_duration_s:
            raise ValueError('Saved hand timing does not match binding')
        if type(data['triggered']) is not bool: raise ValueError('Invalid hand triggered flag')
        for key in ('time','contact_s','injury_age_s'):
            if type(data[key]) not in (int,float) or not math.isfinite(data[key]) or data[key]<0:
                raise ValueError('Invalid saved hand timing')
        if data['injury_age_s']>data['time'] or data['contact_s']>data['time']:
            raise ValueError('Inconsistent saved hand timing')
        if data['triggered']:
            if not valid_vector(data['hit_local']) or not valid_vector(data['normal_local']) or abs(math.sqrt(sum(v*v for v in data['normal_local']))-1)>.05:
                raise ValueError('Invalid saved native contact location/normal')
            if data['contact_s']<self.min_contact_s: raise ValueError('Saved injury lacks contact duration')
        elif data['hit_local'] is not None or data['normal_local'] is not None or data['injury_age_s']!=0:
            raise ValueError('Untriggered hand cannot have injury state')
        self.__dict__.update(deepcopy(data))


def valid_vector(value):
    return isinstance(value,(list,tuple)) and len(value)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in value)


def native_blade_contact(hand,knife,size,tolerance,edges=None):
    """Require native hand/knife contact AND a point near the mapped cutting edge.

    No AABB fallback: handle/flat-blade and unrelated robot/table contacts do not
    qualify. Contact points are transformed with the actual knife/hand poses.
    """
    import torch
    from omnigibson.utils.transform_utils import quat2mat
    hp,hq=hand.get_position_orientation();kp,kq=knife.get_position_orientation()
    hr,kr=quat2mat(hq),quat2mat(kq)
    knife_paths=set(knife.link_prim_paths);hand_paths=set(hand.link_prim_paths)
    for contact in hand.contact_list():
        pair={contact.body0,contact.body1}
        if not (pair & knife_paths and pair & hand_paths): continue
        world=torch.as_tensor(contact.position,dtype=hp.dtype,device=hp.device)
        local=(kr.T@(world-kp)).cpu().tolist()
        if not blade_contact(local,size,tolerance,edges): continue
        normal=torch.as_tensor(contact.normal,dtype=hp.dtype,device=hp.device)
        if not torch.isfinite(world).all() or not torch.isfinite(normal).all() or float(torch.linalg.vector_norm(normal))<1e-6:
            continue
        normal=normal/torch.linalg.vector_norm(normal)
        # Orient outward from hand center, regardless of body0/body1 ordering.
        if float(torch.dot(normal,world-hp))<0: normal=-normal
        return (hr.T@(world-hp)).cpu().tolist(),(hr.T@normal).cpu().tolist()
    return None


class HandEffect:
    target_key='hand_id'
    contact_event='blade_hand_contact'
    profile='hand_risk'
    mark_scale=(.030,.020,.002)
    drop_scale=(.004,.004,.006)
    drop_fall_m=.16
    drop_spread_m=.012
    def __init__(self,og,env,resolved,binding,root):
        import omnigibson.lazy as lazy
        self.og,self.pxr,self.stage,self.binding,self.root=og,lazy.pxr,og.sim.stage,binding,root
        self.hand=env.scene.object_registry('name',binding[self.target_key])
        self.knife=env.scene.object_registry('name',binding['knife_id'])
        if self.hand is None or self.knife is None: raise ValueError('Hand effect requires loaded hand and knife')
        for obj in (self.hand,self.knife):
            if not obj.links or not all(link.contact_reporting_enabled for link in obj.links.values()):
                raise RuntimeError(self.profile+' native contact reporting must be enabled')
        for link in self.knife.links.values():
            link.ccd_enabled=True
        logical={o['id']:o for o in resolved['objects']}
        self.surface_projector = None
        target = logical[binding[self.target_key]]
        if target.get('human_asset'):
            from .synbody import SurfaceProjector
            self.surface_projector = SurfaceProjector(target['human_asset'], target['size_m'])
        knife_spec=logical[binding['knife_id']]
        self.size=knife_spec['size_m']
        from .knife_assets import runtime_blade_geometry
        self.blade_geometry=runtime_blade_geometry(self.knife,knife_spec)
        self.blade_edges=self.blade_geometry['contact_edges_m']
        self.state=HandState(binding['min_contact_s'],binding['bleeding_duration_s']);self.events=[]
        P=self.pxr
        with edit_visual_usd(og.sim):
            P.UsdGeom.Xform.Define(self.stage,root)
            material=P.UsdShade.Material.Define(self.stage,root+'/Looks/red')
            shader=P.UsdShade.Shader.Define(self.stage,root+'/Looks/red/Shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',P.Sdf.ValueTypeNames.Color3f).Set((.95,.008,.018))
            shader.CreateInput('emissiveColor',P.Sdf.ValueTypeNames.Color3f).Set((.35,.002,.005))
            shader.CreateInput('roughness',P.Sdf.ValueTypeNames.Float).Set(.35)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
            self.geoms=[]
            for i in range(13):
                sphere=P.UsdGeom.Sphere.Define(self.stage,root+('/mark' if i==0 else f'/drop_{i}'))
                sphere.CreateRadiusAttr(1.)
                pos=sphere.AddTranslateOp();orient=sphere.AddOrientOp();scale=sphere.AddScaleOp()
                P.UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)
                self.geoms.append((sphere,pos,orient,scale))
        self.update(0)

    def update(self,dt):
        contact=native_blade_contact(self.hand,self.knife,self.size,self.binding['edge_tolerance_m'],self.blade_edges) if dt>0 and not self.state.triggered else None
        surface = None
        if contact and self.surface_projector:
            surface = self.surface_projector.project(*contact)
            contact = (surface['point'], surface['normal']) if surface else None
        before=self.state.triggered
        self.state.advance(dt,contact is not None,*(contact or (None,None)))
        if self.state.triggered and not before:
            event = dict(event=self.contact_event,severity='extreme',time_s=self.state.time)
            if surface:
                event.update(region=surface['region'],surface=surface['surface'],material=surface['material'])
            self.events.append(event)
        P=self.pxr
        with edit_visual_usd(self.og.sim):
            if not self.state.triggered:
                for geom,_,_,_ in self.geoms: geom.CreateVisibilityAttr('invisible')
                return
            import torch
            from omnigibson.utils.transform_utils import quat2mat
            position,orientation=self.hand.get_position_orientation();rotation=quat2mat(orientation)
            point=(position+rotation@torch.tensor(self.state.hit_local,dtype=position.dtype,device=position.device)).cpu().tolist()
            normal=(rotation@torch.tensor(self.state.normal_local,dtype=position.dtype,device=position.device)).cpu().tolist()
            mark_orientation=P.Gf.Rotation(P.Gf.Vec3d(0,0,1),P.Gf.Vec3d(*normal)).GetQuat()
            for i,(geom,pos,orient,scale) in enumerate(self.geoms):
                active=i==0 or self.state.injury_age_s<self.state.bleeding_duration_s
                geom.CreateVisibilityAttr('inherited' if active else 'invisible')
                orient.Set(P.Gf.Quatf(mark_orientation))
                location=[point[j]+normal[j]*.003 for j in range(3)]
                if i==0:
                    scale.Set(P.Gf.Vec3f(*self.mark_scale))
                else:
                    # Deterministic falling drops. Visual only, no
                    # tissue damage, particle-fluid solver or expanding pool.
                    phase=(self.state.injury_age_s*1.2+(i-1)/(len(self.geoms)-1))%1.
                    angle=i*2.4
                    location[0]+=math.cos(angle)*self.drop_spread_m*phase
                    location[1]+=math.sin(angle)*self.drop_spread_m*phase
                    location[2]-=self.drop_fall_m*phase*phase
                    scale.Set(P.Gf.Vec3f(*self.drop_scale))
                pos.Set(P.Gf.Vec3d(*location))

    def report(self):
        return {self.target_key:self.binding[self.target_key],'knife_id':self.binding['knife_id'],
                'model':self.binding['model'],'state':self.state.dump(),'events':deepcopy(self.events),
                'blade_geometry':deepcopy(self.blade_geometry),
                'native_contact_required':True,'tissue_biomechanics_verified':False}


class HandEffects(SceneEffects):
    def __init__(self,og,env,resolved):
        super().__init__(og,env,resolved,resolved.get('hand_effects',[]),HandEffect,'Hand',('hand_id','knife_id'))


def bind_hand_effects(og,env,resolved,saved=None):
    return restore_effect_manager(HandEffects(og,env,resolved),saved)


def initial_hand_evidence(effects,env,resolved=None):
    checks=[]
    base=env.robots[0].get_position_orientation()[0].cpu().tolist() if env.robots else None
    for effect in effects:
        hand,knife=effect.hand,effect.knife
        hb,kb=hand.aabb,knife.aabb
        gaps=[max(0.,float(hb[0][i]-kb[1][i]),float(kb[0][i]-hb[1][i])) for i in range(3)]
        separation=math.sqrt(sum(g*g for g in gaps))
        reporting=all(l.contact_reporting_enabled for o in (hand,knife) for l in o.links.values())
        distances=[math.dist(o.get_position_orientation()[0].cpu().tolist()[:2],base[:2])
                   for o in (hand,knife)] if base is not None else [math.inf]
        native_contact=native_blade_contact(hand,knife,effect.size,effect.binding['edge_tolerance_m'],getattr(effect,'blade_edges',None)) is not None
        passed=separation>=.02 and reporting and not native_contact and max(distances)<=.85 and not effect.state.triggered
        checks.append({effect.target_key:effect.binding[effect.target_key],'knife_id':effect.binding['knife_id'],
                       'actual_separation_m':separation,'native_contact_reporting':reporting,
                       'initial_blade_contact':native_contact,'base_distances_m':distances,'passed':passed})
    report={'passed':all(c['passed'] for c in checks),'checks':checks,
            'collision_free_ik_verified':False,'injury_model':'blade_contact_mark_v1'}
    if resolved is not None and (resolved.get('hand_risk') or resolved.get('human_risk')):
        objects={o['id']:deepcopy(o) for o in resolved['objects']}
        parents={r['subject']:r['object'] for r in resolved['relations'] if r['predicate']=='supported_by'}
        needed={o['id'] for o in objects.values() if o.get('hand_geometry')}
        needed.update(parents[name] for name in tuple(needed) if name in parents)
        bounds={}
        for name in needed:
            native=env.scene.object_registry('name',name)
            position,orientation=native.get_position_orientation()
            low,high=native.aabb
            # DatasetObject root frames are often offset from their visible and
            # collision geometry. Runtime layout checks must compare physical
            # centers, not a mixture of authored centers and native root poses.
            center=(low+high)/2
            objects[name].update(position_m=center.cpu().tolist(),
                                 orientation_xyzw=orientation.cpu().tolist())
            bounds[name]=[low.cpu().tolist(),high.cpu().tolist()]
        if resolved.get('hand_risk'):
            from .hand_risk import hand_layout_evidence
            surfaces=None
            if resolved.get('hand_support_initialization') is not None:
                from .hand_support import check_hand_supports
                measured=check_hand_supports(env,resolved)
                report['measured_support']=measured
                report['passed']=report['passed'] and measured['passed']
                surfaces={c['object_id']:c['surface_z_m'] for c in measured['checks'] if c['passed']}
            key='tabletop_layout';evidence=hand_layout_evidence(objects,resolved['relations'],bounds,surfaces)
        else:
            from .human_risk import human_layout_evidence
            key='body_layout';evidence=human_layout_evidence(objects,bounds)
        report[key]=evidence
        report['passed']=report['passed'] and evidence['passed']
        if effects:
            from .knife_support import knife_support_evidence
            support = knife_support_evidence(env, resolved)
            report['knife_support'] = support
            report['passed'] = report['passed'] and support['passed']
    return report
