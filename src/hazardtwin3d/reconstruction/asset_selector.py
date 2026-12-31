"""Small image-guided model choice, with one optional semantic search expansion."""
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .asset_retrieval import retrieve_assets
from .asset_migration import available, prebuilt
from .execution import RunBudget
from .io import load_json, write_json
from .model_client import image_data_url
from .token_usage import summarize, write_csv


class SelectionCompileError(ValueError):
    """A valid model choice failed scene compilation, eligible for feedback."""


def normalize_search_queries(queries):
    if not isinstance(queries,list) or len(queries)>5:
        raise ValueError('Invalid asset search expansion')
    normalized=[]
    for query in queries:
        if not isinstance(query,str):
            raise ValueError('Invalid asset search expansion')
        query=re.sub(r'[\s-]+','_',query.strip().lower())
        # Query phrases are not asset IDs. A term such as 3d_printer may return
        # no candidates, but must not abort an otherwise valid scene review.
        if not re.fullmatch(r'[a-z0-9][a-z0-9_]*',query):
            raise ValueError('Invalid asset search expansion')
        if query not in normalized:
            normalized.append(query)
    return normalized


GUIDANCE = """Review ONLY authored object assets in this existing scene. Do not audit
or rebuild the whole scene, change poses, relations, lighting, cameras or effects.
Prefer models already built by others (BEHAVIOR, converted HazardArena, SynBody)
over keeping authored geometry. Use the reference image and saved render to judge
function, recognizable shape, and suitability. Be flexible about category names,
style, color, size and small shape details: these alone are not reasons to reject
a usable existing model. A closely related functional model is acceptable when
the image and task support it; do not invent an appliance subtype when ambiguous.
Do not choose a water bottle as water, a bowl as a task sink, or change hand side.
Task knives with calibrated blade-edge contact mappings are preserved by the
tool; an ordinary knife mesh without that mapping cannot replace their function.
The tool preserves object dimensions and placement; human meshes scale uniformly.
Candidate asset_ref IDs must come from this object's candidate list. You cannot
author new assets. Return JSON {"selections":[{"object_id":"...", "asset_ref":
"candidate_id or null", "reason":"image evidence and functional suitability"}],
"search_requests":[{"object_id":"...", "queries":["semantic_category"]}]}.
Include one selection for every object; null means retain the original ONLY when
no suitable existing model has been found. Use JSON null without quotes to retain
an object, never the string "null". If the initial search is too narrow,
request up to 5 related categories per object, including synonyms and reasonable
functional substitutes. There is at most one expanded search. The final response
must select from the expanded candidates or explicitly retain each original.
Only reference and old-scene images are shown: candidate identity/geometry are
described by catalog metadata, not candidate preview images; do not claim to have
seen candidate meshes. Prefer conservative choices when those details are unclear.
Use the surrounding scene geometry and relations: a handmade cabinet may be an
open frame around an existing stove or contain shelf contents. A solid replacement
at the same bounding box can intersect these objects. Prefer a compatible open
model, otherwise retain that original instead of moving the existing scene.
"""


class ModelAssetSelector:
    def __init__(self, reference, output, profile, client_factory):
        self.reference, self.output = Path(reference), Path(output)
        self.profile, self.client_factory = profile, client_factory
        self.runtime_feedback=None
        self.runtime_fixed={}

    def reconsider_runtime(self, groups, snapshot, feedback, previous_report, previous_catalog):
        """One new bounded review; never silently discard unrelated replacements."""
        affected=set(feedback['affected_object_ids'])
        rejected=feedback['rejected_assets']
        previous={r['object_id']:r for r in previous_report['replacements']}
        by_asset={a['id']:a for a in previous_catalog['assets']}
        fixed={}
        for group in groups:
            name=group['object']['id']
            if name in affected:
                group['candidates']=[a for a in group['candidates'] if a['id']!=rejected.get(name)]
            else:
                identifier=(previous[name].get('selected_model_asset_ref',previous[name]['new_asset_ref'])
                            if name in previous else None)
                if identifier is not None and identifier in by_asset and not any(a['id']==identifier for a in group['candidates']):
                    group['candidates'].append(by_asset[identifier])
                fixed[name]=dict(object_id=name,asset_ref=identifier,reason='Preserve the previously selected unaffected asset')
        self.runtime_feedback=feedback
        self.runtime_fixed=fixed
        try:
            result=self(groups,snapshot)
        finally:
            self.runtime_feedback=None
            self.runtime_fixed={}
        decisions={s['object_id']:s for s in result.get('selections',[])}
        decisions.update(fixed)
        result['selections']=list(decisions.values())
        result['runtime_feedback']=feedback
        return result

    def __call__(self, groups, snapshot):
        session = self.output/'asset_selection_runs'/(
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
        session.mkdir(parents=True)
        state = dict(session=str(session))
        usage_path = self.output/'token_usage.json'
        old_calls = load_json(usage_path).get('calls',[]) if usage_path.is_file() else []
        def save():
            calls = state.get('token_calls',[])
            write_json(session/'usage.json',state)
            write_json(usage_path, dict(image_path=str(self.reference),current_session=str(session),
                current_run=summarize(calls),all_runs=summarize(old_calls+calls),calls=old_calls+calls))
            write_csv(self.output/'token_usage.csv',old_calls+calls)
        budget = RunBudget(state,save,max_calls=6,
                           max_seconds=float(os.environ.get('ASSET_SELECTION_TIMEOUT','600')))
        client = self.client_factory()
        resources = Path(os.environ.get('DIGITAL_COUSINS_RESOURCE_DIR',
            str(Path(__file__).resolve().parents[2]/'outputs/.resources')))
        content = [dict(type='text',text='Reference image.'),
                   dict(type='image_url',image_url=dict(url=image_data_url(self.reference),detail='high'))]
        render = self.output/'render/scene.png'
        if render.is_file():
            content.extend([dict(type='text',text='Existing scene render.'),
                            dict(type='image_url',image_url=dict(url=image_data_url(render),detail='high'))])
        validation_feedback = None
        def call(round_number):
            scene_objects = snapshot.get('resolved',{}).get('objects',snapshot['candidate']['scene_spec']['objects'])
            payload = dict(scene_profile=self.profile,objects=groups,
                           search_expansion_allowed=round_number==0,
                           surrounding_scene=[{key:o[key] for key in
                               ('id','asset_ref','semantic_category','position_m','size_m','orientation_xyzw') if key in o}
                               for o in scene_objects],
                           relations=snapshot['candidate']['scene_spec'].get('relations',[]),
                           validation_feedback=validation_feedback,runtime_feedback=self.runtime_feedback)
            write_json(session/f'candidates_{round_number}.json',payload)
            messages = [dict(role='system',content=GUIDANCE),
                        dict(role='user',content=[*content,dict(type='text',text=json.dumps(payload,ensure_ascii=False))])]
            print(f'[assets] Model choosing prebuilt assets for {len(groups)} object(s); pass={round_number+1}',flush=True)
            response = budget.call(client,messages,8192,resources,
                                   dict(role='asset_selector',stage='asset_selection',round=round_number))
            if not isinstance(response,dict):
                raise ValueError('Asset selector response must be a JSON object')
            if self.runtime_feedback:
                selections=response.get('selections',[])
                if not isinstance(selections,list):raise ValueError('selections must be a list')
                response['selections']=[s for s in selections if s.get('object_id') not in self.runtime_fixed]+list(self.runtime_fixed.values())
                response['search_requests']=[r for r in response.get('search_requests',[])
                    if r.get('object_id') in self.runtime_feedback['affected_object_ids']]
            write_json(session/f'decisions_{round_number}.json',response)
            return response
        response = call(0)
        requests = response.get('search_requests',[])
        if not isinstance(requests,list):
            raise ValueError('search_requests must be a list')
        by_id = {g['object']['id']:g for g in groups}
        expanded = False
        if len(requests)>len(groups):
            raise ValueError('Too many asset search requests')
        for request in requests:
            name, queries = request.get('object_id'), request.get('queries',[])
            if name not in by_id:
                raise ValueError('Invalid asset search expansion')
            queries=normalize_search_queries(queries)
            if not queries:
                continue
            group = by_id[name]
            catalog, search = retrieve_assets(dict(schema_version='1.1',assets=group['candidates']),
                queries=queries,profile=self.profile,include_external_inventory=False)
            candidates = {a['id']:a for a in group['candidates']}
            side = group['current_asset'].get('human_asset',{}).get('kind')
            if side not in ('left_hand','right_hand'):
                side = next((s for s in ('left_hand','right_hand') if s in
                             [group['observed_category'],*group['current_asset'].get('compatible_categories',[])]),None)
            for asset in catalog['assets']:
                if self.runtime_feedback and asset['id']==self.runtime_feedback['rejected_assets'].get(name):
                    continue
                if prebuilt(asset) and available(asset) and (not side or not asset.get('human_asset')
                        or asset['human_asset'].get('kind')==side):
                    candidates.setdefault(asset['id'],asset)
            group['candidates'] = list(candidates.values())
            group['expanded_search'] = search
            expanded = True
        if expanded:
            # Each selection is a fresh bounded request; images are sent once.
            response = call(1)
            if response.get('search_requests'):
                raise ValueError('Only one expanded asset search is allowed')
        # Reject collisions before consuming GPU time. Give the model one
        # bounded chance to choose another existing asset or keep the original;
        # do not repair poses or relax scene validation to force acceptance.
        from .asset_migration import replacement_plan, compile_existing_candidate
        def validate_choice():
            def fixed_choices(validation_groups, _):
                for group in validation_groups:
                    group['candidates'] = by_id[group['object']['id']]['candidates']
                return response
            candidate, catalog, _ = replacement_plan(snapshot,snapshot['retrieval_catalog'],
                self.profile,selector=fixed_choices)
            try:
                compile_existing_candidate(candidate,catalog)
            except ValueError as error:
                raise SelectionCompileError(str(error)) from error
        try:
            validate_choice()
        except SelectionCompileError as error:
            validation_feedback = dict(error=str(error), previous_selections=response.get('selections'),
                instruction='Choose an alternative compatible model or retain the conflicting original. Keep all scene poses and relations unchanged. No further search expansion.')
            print(f'[assets] Selection compile check failed; asking model to reconsider: {error}',flush=True)
            response = call(2)
            if response.get('search_requests'):
                raise ValueError('Validation reconsideration cannot expand search again')
            rejected=[]
            for _ in range(len(groups)+1):
                try:
                    validate_choice()
                    break
                except SelectionCompileError as remaining:
                    blocked=[s for s in response.get('selections',[]) if s.get('asset_ref') is not None
                             and s['object_id'] not in self.runtime_fixed
                             and f"'{s['object_id']}'" in str(remaining)]
                    if not blocked:raise
                    for choice in blocked:
                        rejected.append(dict(object_id=choice['object_id'],asset_ref=choice['asset_ref'],error=str(remaining)))
                        choice.update(asset_ref=None,reason='The submitted replacement failed geometric validation; retain this original and preserve unrelated choices')
            else:
                raise SelectionCompileError('Asset validation recovery did not converge')
            if rejected:response['tool_rejected_replacements']=rejected
            response['validation_reconsidered'] = True
        write_json(session/'validated_decisions.json',response)
        response.update(model_calls=state.get('model_calls',0),selection_directory=str(session))
        return response
