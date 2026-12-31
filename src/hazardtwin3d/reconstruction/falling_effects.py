"""Impact-driven replacement with four independently simulated rigid chunks."""
import math
from copy import deepcopy
from .scene_effects import SceneEffects, restore_effect_manager
from .fire_effects import edit_visual_usd


class FallingState:
    def __init__(self, initial_bottom, min_drop=.12):
        self.initial_bottom = float(initial_bottom)
        self.min_drop = float(min_drop)
        self.time = self.max_drop = 0.
        self.broken = False
        self.stage = 'supported'

    def advance(self, dt, bottom, impact):
        if not all(math.isfinite(v) for v in (dt,bottom)) or dt < 0:
            raise ValueError('Falling dt/bottom must be finite and dt nonnegative')
        self.time += dt
        self.max_drop = max(self.max_drop, self.initial_bottom-bottom)
        if self.max_drop >= self.min_drop and impact: self.broken = True
        self.stage = 'broken' if self.broken else 'falling' if self.max_drop>.025 else 'supported'

    def dump(self): return deepcopy(vars(self))

    def restore(self, data):
        if set(data) != set(vars(self)): raise ValueError('Invalid falling state fields')
        for key in ('initial_bottom','min_drop','time','max_drop'):
            if isinstance(data[key],bool) or not isinstance(data[key],(int,float)) or not math.isfinite(data[key]):
                raise ValueError(f'Invalid falling state {key}')
        if min(data['min_drop'],data['time'],data['max_drop']) < 0 or type(data['broken']) is not bool:
            raise ValueError('Invalid falling state values')
        if data['stage'] not in ('supported','falling','broken') or (data['stage']=='broken') != data['broken']:
            raise ValueError('Invalid falling stage')
        self.__dict__.update(deepcopy(data))


def impact_geometry(bounds, target, initial_bottom, min_drop=.12, tolerance=.025):
    overlap = all(min(bounds[1][i],target[1][i])-max(bounds[0][i],target[0][i])>0 for i in (0,1))
    return overlap and target[1][2] <= initial_bottom-min_drop and abs(bounds[0][2]-target[1][2])<=tolerance


def chunk_layout(size, count=4):
    if count != 4: raise ValueError('impact_chunks_v1 requires exactly four chunks')
    return [dict(offset=[x*size[0]*.26,y*size[1]*.26,0],
                 velocity=[x*.18,y*.18,.10], angular_velocity=[y*1.2,-x*1.2,x*.6])
            for x,y in ((-1,-1),(-1,1),(1,-1),(1,1))]


def initial_falling_evidence(effects, tolerance=.04):
    """Detect actual falls below fixed furniture, allowing stacks/trays to settle.

    Nominal bounding-box heights are not contact surfaces for hollow native assets.
    Arrangement and direct support fidelity remain the shared auditor's job.
    """
    checks = []
    for effect in effects:
        bottom = effect.bounds(effect.source)[0][2]
        top = effect.bounds(effect.initial_support)[1][2]
        checks.append(dict(object_id=effect.binding['object_id'],
                           support_id=effect.binding['support_id'],
                           anchor_id=effect.binding['initial_support_id'],
                           actual_bottom_m=round(bottom,4), anchor_top_m=round(top,4),
                           below_anchor_m=round(max(0.,top-bottom),4),
                           broken=effect.state.broken,
                           passed=not effect.state.broken and bottom>=top-tolerance))
    return {'method':'actual_fixed_support_height', 'checks':checks,
            'passed':all(check['passed'] for check in checks)}


class FallingEffect:
    def __init__(self, og, env, resolved, binding, root):
        self.og, self.binding, self.root = og, binding, root
        self.logical = {o['id']:o for o in resolved['objects']}
        self.source_spec = self.logical[binding['object_id']]
        lookup = lambda name: env.scene.object_registry('name',name)
        self.source = lookup(binding['object_id'])
        self.initial_support = lookup(binding['initial_support_id'])
        self.fragments = [lookup(name) for name in binding['fragment_ids']]
        if self.source is None or self.initial_support is None or any(o is None for o in self.fragments):
            raise ValueError('Falling effect source/fragments are missing from loaded scene')
        self.targets = [(o['id'],lookup(name)) for o in resolved['objects']
                        if o.get('fixed_base') and o['id'] != binding['object_id']
                        and o['object_type'] != 'Robot'
                        for name in o.get('engine_objects', [o['id']])]
        self.originals = [lookup(name) for name in self.source_spec.get('engine_objects',[binding['object_id']])]
        if any(o is None for o in self.originals): raise ValueError('Falling object decoration is missing')
        from omnigibson.utils.transform_utils import relative_pose_transform
        self.parts = [(o,relative_pose_transform(*o.get_position_orientation(),*self.source.get_position_orientation()))
                      for o in self.originals if o is not self.source]
        self.state = FallingState(self.bounds(self.source)[0][2],binding['min_drop_m'])
        self.events, self.activated = [], False
        self.contact = {'target_id':None,'method':'not_in_contact'}
        self._inactive()

    @staticmethod
    def bounds(obj): return [v.cpu().tolist() for v in obj.aabb]

    def _inactive(self):
        with edit_visual_usd(self.og.sim):
            for part in self.originals:
                part.visible = not (part is self.source and self.source_spec.get('hidden_root',False))
            for link in self.source.links.values(): link.visual_only = False
            for fragment in self.fragments:
                fragment.visible = False
                for link in fragment.links.values(): link.visual_only = True
        self.activated = False

    def _break(self, reposition=True):
        import torch
        from omnigibson.utils.transform_utils import quat2mat
        position, orientation = self.source.get_position_orientation()
        rotation = quat2mat(orientation)
        # Use actual physics size after native model loading, not a hardcoded room scale.
        low,high = self.bounds(self.source)
        position = torch.tensor([(low[i]+high[i])/2 for i in range(3)],dtype=position.dtype,device=position.device)
        if reposition:
            position[2] = max(float(position[2]),self.contact['surface_z_m']+self.source_spec['size_m'][2]*.425+.003)
        layout = chunk_layout(self.source_spec['size_m'])
        with edit_visual_usd(self.og.sim):
            for part in self.originals: part.visible = False
            for link in self.source.links.values(): link.visual_only = True
            self.source.keep_still()
            for fragment, chunk in zip(self.fragments,layout):
                if reposition:
                    tensor = lambda value: torch.tensor(value,dtype=position.dtype,device=position.device)
                    fragment.set_position_orientation(position+rotation@tensor(chunk['offset']),orientation)
                fragment.visible = True
                for link in fragment.links.values(): link.visual_only = False
                if reposition:
                    fragment.set_linear_velocity(rotation@tensor(chunk['velocity']))
                    fragment.set_angular_velocity(tensor(chunk['angular_velocity']))
        self.activated = True

    def update(self, dt):
        from omnigibson.utils.transform_utils import pose_transform
        if self.state.broken:
            if not self.activated: self._break(reposition=False)
            self.source.keep_still()
            self.state.advance(dt,self.state.initial_bottom-self.state.max_drop,False)
            return
        if self.activated: self._inactive()  # restoration of an intact snapshot
        for part, offset in self.parts:
            part.set_position_orientation(*pose_transform(*self.source.get_position_orientation(),*offset))
        bounds = self.bounds(self.source)
        impact = False
        self.contact = {'target_id':None,'method':'not_in_contact'}
        for name,target in self.targets:
            if target is None: continue
            if not impact_geometry(bounds,self.bounds(target),self.state.initial_bottom,self.state.min_drop): continue
            from .physical_evidence import native_contact_evidence
            evidence = native_contact_evidence(self.source, [target])
            if not evidence['touching']: continue
            self.contact = dict(target_id=name, surface_z_m=self.bounds(target)[1][2],
                                method=evidence['method'], pairs=evidence['pairs'])
            impact = True
            break
        previous = self.state.stage
        self.state.advance(dt,bounds[0][2],impact and self.binding.get('breakable', True))
        if not self.events or previous != self.state.stage:
            self.events.append(dict(time_s=self.state.time,stage=self.state.stage,**self.contact))
        if self.state.broken: self._break()

    def report(self):
        return {**self.binding,'state':self.state.dump(),'events':deepcopy(self.events),
                'contact':deepcopy(self.contact),'fragment_physics':'native_rigid_chunks' if self.fragments else 'none',
                'fragments_active':self.activated,
                'fragment_visibility':{name:bool(obj.visible) for name,obj in zip(self.binding['fragment_ids'],self.fragments)},
                'fracture_solver':False,'pixel_visibility_verified':False}

    def restore(self, data):
        """Restore a snapshot without treating cached bounds as a new impact.

        The simulator restores body poses separately. update(0) is not a pure
        visual refresh: it advances max_drop and may append an impact event.
        """
        self.state.restore(data['state'])
        self.events = deepcopy(data.get('events', []))
        self.contact = deepcopy(data.get('contact', {'target_id':None,'method':'not_in_contact'}))
        if self.state.broken:
            self._break(reposition=False)
        else:
            self._inactive()


class FallingEffects(SceneEffects):
    def __init__(self,og,env,resolved):
        super().__init__(og,env,resolved,resolved.get('falling_effects',[]),
                         FallingEffect,'Falling',('object_id','support_id'))


def bind_falling_effects(og,env,resolved,saved=None):
    return restore_effect_manager(FallingEffects(og,env,resolved),saved)
