"""Two agents: image-to-scene generation and independent GPT audit."""
from hazardtwin3d.visualization.policy import generator_simple, auditor_simple
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .audit import audit_messages, validate_audit, failure_audit_messages, validate_failure_audit, normalize_audit, route_repairs, ignored_audit_issue
from .round_memory import (attach_memory, candidate_changes, estimate_input, memory_view,
                           record_attempt, reconcile_audit, update_findings, validate_reviews)
from .token_usage import normalize_usage
from .context_transport import content_hash, estimate_conversation
from .scene_graph import apply_patch
from .prompt_context import REVISION_SYSTEM, catalog_summary, compact_json
from .token_usage import summarize, write_csv
from .execution import RunBudget, BudgetExceeded, resource_lock
from .io import copy_reference_image, load_json, write_json
from .model_client import image_data_url, TransientModelError
from .pipeline import compile_candidate, normalize_scenario_additions
from .prompts import SCENE_PROFILES, STRICT_JSON_OUTPUT, observation_messages, planning_messages
from .schema import validate_asset_catalog, validate_observation

# Conservative placement envelope, not a collision-free IK guarantee.
KITCHEN_WORK_RADIUS_M = 0.75
POT_APPROACH_CLEARANCE_M = 0.08
REACH_REPAIR_MARGIN_M = 0.10


def _token_limit(name, default):
    value = int(os.environ.get(name, str(default)))
    if value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _needs_full_candidate_recovery(error):
    """Return true when replaying the failed response would compound damage."""
    text = str(error).lower()
    return text.startswith('observation.') or any(marker in text for marker in (
        'finish_reason=length',
        'no valid json',
        'invalid json',
        'empty content',
        'returned no valid json',
        'model response must be text',
        'generator must return exactly',
        'observation and scene_spec must be json objects',
        'both observation and scene_spec require',
    ))


def _reach_layout_feedback(resolved):
    source = resolved['robot'].get('source_observation_id')
    moves = [item for item in resolved.get('geometry_adjustments', []) if item['object_id'] == source]
    if not moves:
        return ''
    return (' Compiler overlap repair moved the robot/support assembly: ' + compact_json(moves)
            + '. Moving it back alone may recreate the same collision and be undone. '
            'Resize the pedestal footprint, choose a clear approach side, or relocate the cooking station together; '
            'preserve support and check pot AND knob reach after overlap repairs.')


def _reach_position_hint(base, target, radius=KITCHEN_WORK_RADIUS_M - REACH_REPAIR_MARGIN_M):
    """Suggest a same-height base pose with margin inside a 3D reach sphere."""
    vertical = target[2] - base[2]
    if abs(vertical) >= radius:
        return None  # No XY translation can satisfy this 3D distance target.
    horizontal_limit = math.sqrt(max(0.0, radius * radius - vertical * vertical))
    dx, dy = target[0] - base[0], target[1] - base[1]
    distance = math.hypot(dx, dy)
    if distance <= horizontal_limit or distance < 1e-9:
        return None
    scale = max(0.0, (distance - horizontal_limit) / distance)
    return [round(base[0] + dx * scale, 3), round(base[1] + dy * scale, 3), round(base[2], 3)]


def validate_kitchen_reach(resolved, categories):
    """Keep each cooking station within a conservative base-to-tool envelope."""
    objects = {obj["id"]: obj for obj in resolved["objects"]}
    base = resolved["robot"]["position_m"]
    checks = []
    for pot in categories["pot"]:
        obj = objects[pot["id"]]
        target = list(obj["position_m"])
        target[2] += obj["size_m"][2] / 2 + POT_APPROACH_CLEARANCE_M
        distance = math.dist(base, target)
        if distance > KITCHEN_WORK_RADIUS_M + 1e-9:
            suggested = _reach_position_hint(base, target)
            hint = (f" At the current base height, move the base and its pedestal together toward approximately "
                    f"{suggested} m (0.10 m margin), then recheck pot and knob reach."
                    if suggested else " Change the robot base height or move the cooking station; horizontal movement alone cannot meet the 0.65 m repair target.")
            raise ValueError(
                f"Robot cannot reach cooking station {pot['id']}: base {base}, "
                f"pot approach target {target}, distance {distance:.3f} m exceeds "
                f"{KITCHEN_WORK_RADIUS_M:.2f} m working radius. Move the robot AND its "
                "pedestal closer to the stove, or move the stove and pot together; "
                "adjust pedestal height as needed. Camera changes do not fix reachability." + hint + _reach_layout_feedback(resolved)
            )
        checks.append({"pot_id": pot["id"], "approach_target_m": target,
                       "base_distance_m": distance, "working_radius_m": KITCHEN_WORK_RADIUS_M})
    controls = resolved.get('stove_controls', [])
    if {c['stove_id'] for c in controls} != {s['id'] for s in categories['stove']} or len(controls) != len(categories['stove']):
        raise ValueError('Every stove must have exactly one physical gas knob control')
    for control in controls:
        distance = math.dist(base, control['approach_target_m'])
        if distance > KITCHEN_WORK_RADIUS_M + 1e-9:
            suggested = _reach_position_hint(base, control['approach_target_m'])
            hint = (f" At the current base height, move the base and its pedestal together toward approximately "
                    f"{suggested} m (0.10 m margin), then recheck pot and knob reach."
                    if suggested else " Change the robot base height or stove placement; horizontal movement alone cannot meet the 0.65 m repair target.")
            raise ValueError(f"Robot cannot reach stove knob {control['object_name']}: distance {distance:.3f} m "
                             f"exceeds {KITCHEN_WORK_RADIUS_M:.2f} m working radius. Move the robot and pedestal "
                             "to the stove front; both the knob and pot must be within reach." + hint + _reach_layout_feedback(resolved))
        checks.append({'knob_id': control['object_name'], 'approach_target_m': control['approach_target_m'],
                       'base_distance_m': distance, 'working_radius_m': KITCHEN_WORK_RADIUS_M})
    from .stove_controls import verify_knob_approach_clearance
    resolved["knob_approach_clearance"] = verify_knob_approach_clearance(resolved)
    resolved["reachability"] = {"method": "conservative_base_to_task_approach_distance",
                               "collision_free_ik_verified": False, "checks": checks}


def validate_kitchen_scene(spec, resolved, catalog):
    """Require actual simulator assets, not labels on generic geometry."""
    robots = resolved["omnigibson_config"].get("robots", [])
    if len(robots) != 1 or robots[0].get("type") != "FrankaPanda":
        raise ValueError("Kitchen requires exactly one FrankaPanda robot")
    categories = {}
    for obj in spec["objects"]:
        asset = catalog[obj["asset_ref"]]
        categories.setdefault(asset["category"], []).append(obj)
    for category in ("stove", "pot", "cooking_oil"):
        if not categories.get(category):
            raise ValueError(f"Kitchen is missing required category {category}")
    for category in ("stove", "pot"):
        for obj in categories[category]:
            if catalog[obj["asset_ref"]].get("object_type") != "DatasetObject":
                raise ValueError(f"Kitchen {category} must use a native DatasetObject asset")
    relations = {(r["subject"], r["predicate"], r["object"]) for r in spec.get("relations", [])}
    stove_ids = {o["id"] for o in categories["stove"]}
    pot_ids = {o["id"] for o in categories["pot"]}
    for pot in pot_ids:
        if not any((pot, "supported_by", stove) in relations for stove in stove_ids):
            raise ValueError(f"Pot {pot} must be supported_by a stove")
    for oil in categories["cooking_oil"]:
        if not any((oil["id"], "contained_in", pot) in relations for pot in pot_ids):
            raise ValueError(f"Oil {oil['id']} must be contained_in a pot")
    validate_kitchen_reach(resolved, categories)


def generation_messages(reference, scene_id, catalog, previous=None, feedback=None, previous_render=None,
                        profile='kitchen_oil_fire', full_rules=True, memory=None,
                        force_full_candidate=False):
    if generator_simple():
        from hazardtwin3d.visualization.policy import generation_messages as simple_messages
        return simple_messages(reference, scene_id, catalog, previous, feedback, previous_render, profile)
    observation = observation_messages(scene_id, str(reference), image_data_url(reference), profile=profile)
    planning = planning_messages({}, catalog, profile=profile)
    system = (
        'You are the image-to-scene generator. In ONE response analyze the reference and generate its buildable scene. '
        'The following sections define the schemas and rules of your two output fields, not separate agent calls.\n'
        + observation[0]['content'] + '\nSCENE SPECIFICATION RULES:\n' + planning[0]['content']
        + '\nFINAL RESPONSE CONTRACT: return exactly {"observation":{...},"scene_spec":{...}}. '
        'observation follows the observation schema above; scene_spec follows the scene specification schema above. '
        'Both scene_id fields must equal the supplied scene_id. Use matching observed IDs across both fields. '
        'Analyze the image yourself; do not wait for another recognition agent. '
        'Correct recognition as well as layout when feedback warrants it; preserve correct identities. '
        'Return declarative JSON only, never executable Python or shell commands. '
        'Physical relations may be declared as explicit hypotheses in relation_assumptions: '
        '[{subject,predicate,object,reason}]. Do not invent observation evidence. '
        'Objects may use relative_pose: {parent,position_m,yaw_deg}, agreeing with a physical relation. '
        'EXCEPTION to the full-pair contract: during revision you MAY return exactly {"patch":{...}}. Prefer {"patch":{"objects":{"existing_id":{"position_m":[x,y,z]}}}} '
        'instead of replacing correct objects. Patches may also merge camera, lighting, robot; '
        'add/remove relations with relations_add/relations_remove; replace relation_assumptions or observation. '
        'No fixed layout template: preserve reference-specific objects, arrangement and scale.')
    if previous is not None and not full_rules:
        system = REVISION_SYSTEM
        if profile in ("electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"):
            # Keep the shared patch contract, remove cooking-specific instructions.
            system = system[:system.index("For kitchen_oil_fire keep")] + system[system.index("Final compilation may resolve"): ]
    if profile == "falling_risk":
        from .falling_risk import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "electrical_hazard":
        from .electrical_hazard import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "human_risk":
        from .human_risk import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "hand_risk":
        from .hand_risk import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    if profile == "water_safety":
        from .water_safety import PLANNING_GUIDANCE
        system += PLANNING_GUIDANCE
    system += '\nOptional scene_spec.layout_preferences=[{subject,object,gap_m,max_shift_m,reason}] requests bounded adjacency repair; defaults gap=0.02m, max_shift=0.35m. Preserve reference-specific openings and working clearance. Patches may replace this list.'
    from .asset_retrieval import ASSET_SELECTION_GUIDANCE
    system += ASSET_SELECTION_GUIDANCE
    from .prompts import ROBOT_PLANNING_GUIDANCE, ROOM_PLANNING_GUIDANCE
    system += ROBOT_PLANNING_GUIDANCE + ROOM_PLANNING_GUIDANCE
    from .render_policy import render_guidance
    system += render_guidance()
    system += '\nThe asset catalog is a summary; asset defaults and internal detail geometry are retained by the framework.'
    system += ('\nThe supplied current complete candidate is the state authority. '
               'Earlier assistant responses included in this request are diagnostic attempts from this round only. '
               'Valid changes are already reflected in the current candidate; do not replay old patches '
               'or revert it to an earlier response. Use the attempt results to avoid repeating failed repairs '
               'and address the latest validation error and current repair request.')
    content = copy.deepcopy(observation[1]['content'])
    content.append({'type':'text', 'text':f'scene_id={scene_id}; scene_profile={profile}'})
    system += '\nAllowed asset catalog:\n' + compact_json(catalog_summary(catalog))
    if previous is not None:
        content.append({'type': 'text', 'text': 'Current complete candidate:\n' + compact_json(previous)
                        + '\nIndependent audit / tool feedback:\n' + compact_json(compact_feedback(feedback))})
    system += '\nUse repair memory to avoid failed approaches. Recheck previously verified constraints after related changes; do not treat past verdicts as current proof.'
    if force_full_candidate:
        system += ('\nRECOVERY MODE: the previous response was incomplete or failed schema validation. '
                   'Return exactly one complete JSON object with top-level keys '
                   '"observation" and "scene_spec". Do not return a patch. '
                   'Correct the reported invalid fields using the original reference image. '
                   'Repeat the complete candidate, including every object, relation, camera, lighting and robot field. '
                   'Do not refer to the previous response, omit fields, use markdown, or add commentary.')
    system += STRICT_JSON_OUTPUT
    if memory:
        content.append({'type': 'text', 'text': 'CROSS-ROUND REPAIR MEMORY:\n' + compact_json(memory_view(memory))})
    if previous_render is not None:
        content.extend([{'type': 'text', 'text': 'PREVIOUS SIMULATION RENDER: use only to repair the scene; observation must describe the original reference.'},
                        {'type': 'image_url', 'image_url': {'url': image_data_url(previous_render), 'detail': 'high'}}])
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]


def compact_feedback(feedback):
    result = copy.deepcopy(feedback)
    if isinstance(result, dict) and isinstance(result.get('tool_failure'), dict):
        result['tool_failure'].pop('candidate', None)
    return result


class MultiSceneAgents:
    def __init__(self, generator_client, audit_client, catalog, renderer, profile="kitchen_oil_fire", object_budget=48, custom_asset_budget=16):
        if profile not in SCENE_PROFILES:
            raise ValueError("Unsupported scene profile")
        if type(object_budget) is not int or not 1 <= object_budget <= 128 or type(custom_asset_budget) is not int or not 1 <= custom_asset_budget <= 32:
            raise ValueError("Object/asset budgets must be integers in 1-128 / 1-32")
        self.object_budget, self.custom_asset_budget = object_budget, custom_asset_budget
        self.profile = profile
        validate_asset_catalog(catalog)
        self.generator, self.auditor = generator_client, audit_client
        from .asset_retrieval import retrieve_assets
        self.catalog, self.asset_search = retrieve_assets(catalog, profile=profile)
        self.renderer = renderer

    def _complete(self, client, messages, max_tokens, directory=None, stage=None, attempt=None):
        limit = int(os.environ.get('SCENE_CONTEXT_INPUT_LIMIT', '192000'))
        threshold = int(os.environ.get('SCENE_CONTEXT_REBUILD_THRESHOLD', '128000'))
        if limit < 1024:
            raise ValueError('SCENE_CONTEXT_INPUT_LIMIT must be at least 1024')
        if threshold < 1024:
            raise ValueError('SCENE_CONTEXT_REBUILD_THRESHOLD must be at least 1024')
        threshold = min(threshold, limit)
        budget = getattr(self, '_budget', None)
        store = budget.state.setdefault('context_windows', {}) if budget else self.__dict__.setdefault('_context_windows', {})
        key = str(directory) + ':' + str(stage)
        window = store.setdefault(key, {'epoch': 0, 'estimated_tokens': 0})
        conversation = client is self.generator and stage == 'generation' and directory
        # Only loopback clients send the Codex conversation headers. Direct APIs
        # receive their full messages on every request and are estimated statelessly.
        from urllib.parse import urlsplit
        endpoint = getattr(client, 'url', None)
        threaded = bool(conversation and (not endpoint or urlsplit(endpoint).hostname in ('127.0.0.1', 'localhost', '::1')))
        fresh, fresh_state = estimate_conversation(messages) if threaded else (estimate_input(messages), None)
        previous_state = window.get('transport_state') if threaded else None
        # Older checkpoints or uncertain interrupted requests cannot establish a delta.
        reset = bool(threaded and window['estimated_tokens'] and previous_state is None)
        delta, next_state = estimate_conversation(messages, previous_state) if threaded else (fresh, None)
        projected = window['estimated_tokens'] + delta if previous_state else fresh
        reset = reset or bool(threaded and window['estimated_tokens'] and (projected > threshold or fresh > limit))
        if conversation and (reset or fresh > limit):
            # Keep full current state and bounded repair memory; discard replayed attempts.
            messages = messages[:2]
            fresh, fresh_state = estimate_conversation(messages) if threaded else (estimate_input(messages), None)
            projected, next_state = fresh, fresh_state
        if fresh > limit:
            raise BudgetExceeded(f'Essential {stage} context estimate {fresh} exceeds input budget {limit}; '
                                 'full current state retained, request not sent. Increase SCENE_CONTEXT_INPUT_LIMIT or reduce scene assets.', kind='input')
        if reset:
            window['epoch'] += 1
            window['estimated_tokens'] = 0
            print(f'[context] {directory.name} {stage}: rebuilding conversation from current state and repair memory', flush=True)
        self._context_epoch = window['epoch']
        self._last_context_reset = reset
        if directory:
            write_json(directory / f'{stage}_context_attempt_{attempt}.json', {
                'input_limit': limit, 'rebuild_threshold': threshold, 'estimated_input_tokens': projected,
                'estimate_method': 'Shared proxy serialization, UTF-8 bytes/2, 8192 per newly attached image' if threaded else 'Stateless full messages estimate',
                'conversation_epoch': window['epoch'], 'conversation_reset': reset,
                'history_messages': max(0, len(messages) - 2)})
        window['estimated_tokens'] = projected + max_tokens  # Reserve for interrupted/transport attempts.
        window.pop('transport_state', None)  # A failed/interrupted request forces a fresh thread next time.
        window.pop('message_fingerprints', None)
        if budget:
            budget.save()
        calls_before = budget.state.get('model_calls', 0) if budget else 0
        try:
            result = self._request(client, messages, max_tokens, directory, stage, attempt)
        except BudgetExceeded:
            # Restore only if no transport attempt could have changed the thread.
            sent = budget and budget.state.get('model_calls', 0) != calls_before
            if not sent and previous_state is not None and not reset:
                window['transport_state'] = previous_state
                window['estimated_tokens'] = projected - delta
            elif not sent:
                window['estimated_tokens'] = 0
            if budget:
                budget.save()
            raise
        usage = normalize_usage(getattr(client, 'last_usage', None))
        metadata = getattr(client, 'last_proxy_metadata', None) or {}
        if threaded and metadata.get('conversation_reused') is False:
            # Eviction, proxy restart or compaction discarded the previous image set.
            projected, next_state = estimate_conversation(messages)
        incoming = usage['input_tokens'] if usage['input_tokens'] is not None else projected
        outgoing = usage['output_tokens'] if usage['output_tokens'] is not None else estimate_input([{'content': compact_json(result)}])
        window['estimated_tokens'] = incoming + outgoing
        if threaded and metadata.get('context_mode', 'conversation') == 'conversation':
            next_state['reply_hash'] = content_hash(result)
            window['transport_state'] = next_state
        if budget:
            budget.save()
        return result

    def _request(self, client, messages, max_tokens, directory=None, stage=None, attempt=None):
        context_mode = 'conversation' if client is self.generator and stage == 'generation' and directory else 'snapshot'
        if getattr(self, '_budget', None):
            return self._budget.call(client, messages, max_tokens, self._resources,
                {"role":"generator" if client is self.generator else "auditor", "stage":stage,
                 "context_mode":context_mode, "conversation_scope":"round",
                 "conversation_epoch":getattr(self, "_context_epoch", 0),
                 "round":directory.name if directory else None, "attempt":attempt, "directory":str(directory) if directory else None})
        old_mode = getattr(client, 'context_mode', None)
        old_id = getattr(client, 'conversation_id', None)
        try:
            if hasattr(client, 'context_mode'):
                client.context_mode = context_mode
            if context_mode == 'conversation' and old_id is not None:
                client.conversation_id = hashlib.sha256((str(directory.resolve()) + ':' + str(getattr(self, '_context_epoch', 0))).encode()).hexdigest()
            return client.complete_json(messages, max_tokens=max_tokens)
        finally:
            if old_mode is not None:
                client.context_mode = old_mode
            if old_id is not None:
                client.conversation_id = old_id

    def _generate(self, reference, scene_id, directory, previous, feedback, attempts, previous_render=None):
        budget = getattr(self, '_budget', None)
        pending = budget.state.get('pending_generation', {}) if budget else {}
        resume_attempt = pending.get('directory') == str(directory)
        base_feedback = pending.get('base_feedback', feedback) if resume_attempt else feedback
        if resume_attempt:
            previous, feedback = pending['candidate'], pending['feedback']
            if (directory / 'asset_catalog.json').is_file():
                self.catalog = load_json(directory / 'asset_catalog.json')
        messages = generation_messages(reference, scene_id, self.catalog, previous, feedback, previous_render, self.profile, full_rules=previous is None, memory=getattr(self, '_scene_memory', None))
        write_json(directory / 'generation_context.json', {'context_mode':'conversation', 'conversation_scope':'round', 'scope':'full', 'included_attempts':[]})
        capacity_rule = (f'\nFramework capacity overrides the earlier default limits: up to {self.object_budget} objects '
            f'and {self.custom_asset_budget} authored assets. Use only what the reference needs, never fill the budget.')
        messages[0]['content'] += capacity_rule
        patch_base = previous
        round_history = pending['history'] if resume_attempt else []
        messages.extend(copy.deepcopy(round_history))
        active_feedback = feedback
        for attempt in range(pending['attempt'] if resume_attempt else 1, attempts + 1):
            if budget:
                budget.state['pending_generation'] = {'directory': str(directory), 'attempt': attempt,
                    'candidate': copy.deepcopy(patch_base), 'feedback': copy.deepcopy(active_feedback),
                    'base_feedback': copy.deepcopy(base_feedback),
                    'history': copy.deepcopy(round_history)}
                budget.save()
            # Keep reasoning enabled independently from the completion cap.
            # A generous but bounded cap prevents one DeepSeek response from
            # consuming the whole scene budget with hidden reasoning/output.
            candidate = self._complete(
                self.generator, messages,
                _token_limit('GENERATION_MAX_OUTPUT_TOKENS', 131072),
                directory, 'generation', attempt)
            if getattr(self, '_last_context_reset', False):
                round_history.clear()
            write_json(directory / f'generation_attempt_{attempt}.json', candidate)
            response = copy.deepcopy(candidate)
            before_attempt = copy.deepcopy(patch_base)
            try:
                if isinstance(candidate, dict) and set(candidate) == {'patch'}:
                    patch = candidate['patch']
                    # Compatibility with older revision prompts that wrapped a
                    # complete replacement under patch.scene_spec. Treat it as
                    # a full candidate only when the replacement is an object;
                    # partial patches continue through the strict patch API.
                    if (isinstance(patch, dict) and set(patch) == {'scene_spec'}
                            and isinstance(patch['scene_spec'], dict)
                            and isinstance(patch_base, dict)
                            and isinstance(patch_base.get('observation'), dict)):
                        candidate = {'observation': copy.deepcopy(patch_base['observation']),
                                     'scene_spec': patch['scene_spec']}
                    else:
                        write_json(directory / f'local_patch_{attempt}.json', patch)
                        candidate = apply_patch(patch_base, patch)
                if generator_simple():
                    if not isinstance(candidate, dict) or set(candidate) != {'scene_spec'}:
                        raise ValueError('Return exactly scene_spec, with no observation')
                    candidate['observation'] = {'scene_id': scene_id, 'objects': [], 'relations': [], 'ablation_absent': True}
                if (not generator_simple() and isinstance(candidate, dict)
                        and set(candidate) == {'scene_spec'} and isinstance(patch_base, dict)
                        and isinstance(patch_base.get('observation'), dict)):
                    candidate['observation'] = copy.deepcopy(patch_base['observation'])
                if not isinstance(candidate, dict) or set(candidate) != {'observation', 'scene_spec'}:
                    raise ValueError('Generator must return exactly observation and scene_spec')
                observation, spec = candidate['observation'], candidate['scene_spec']
                if not isinstance(observation, dict) or not isinstance(spec, dict):
                    raise ValueError('observation and scene_spec must be JSON objects')
                if not all(isinstance(value.get('objects'), list) and value['objects']
                           and all(isinstance(obj, dict) and isinstance(obj.get('id'), str)
                                   for obj in value['objects']) for value in ((spec,) if generator_simple() else (observation, spec))):
                    raise ValueError('Both observation and scene_spec require nonempty objects lists with stable ids; preserve the supplied full candidate')
                patch_base = copy.deepcopy(candidate)
                write_json(directory / 'expanded_candidate.json', patch_base)
                from .asset_retrieval import retrieve_assets
                self.catalog, observed_search = retrieve_assets(self.catalog,
                    queries=[obj.get('category','') for obj in observation['objects']]
                            + [asset.get('category','') for asset in spec.get('custom_assets', [])
                               if isinstance(asset, dict)], profile=self.profile,
                    synbody_subject=getattr(self, '_synbody_subject', None))
                self.asset_search.setdefault('observation_searches', []).append(observed_search)
                write_json(directory / 'asset_search.json', self.asset_search)
                write_json(directory / 'asset_catalog.json', self.catalog)
                observation['scene_profile'] = spec['scene_profile'] = self.profile
                observation['object_budget'] = spec['object_budget'] = self.object_budget
                spec['custom_asset_budget'] = self.custom_asset_budget
                if not generator_simple():
                    validate_observation(observation, profile=self.profile)
                if observation['scene_id'] != scene_id or spec.get('scene_id') != scene_id:
                    raise ValueError('Both scene_id fields must match the supplied reference scene_id')
                normalize_scenario_additions(spec, observation, self.profile)
                patch_base = copy.deepcopy(candidate)
                write_json(directory / 'expanded_candidate.json', patch_base)
                resolved, effective = compile_candidate(spec, observation, self.catalog, self.profile, validate_kitchen_scene if self.profile == 'kitchen_oil_fire' else None)
                custom_ids = {a['id'] for a in spec.get('custom_assets', [])}
                known_ids = {a['id'] for a in self.catalog['assets']}
                self.catalog['assets'].extend(copy.deepcopy(a) for a in effective['assets']
                    if a['id'] not in custom_ids and a['id'] not in known_ids)
                write_json(directory / 'asset_catalog.json', self.catalog)
                write_json(directory / 'scene_observation.json', observation)
                write_json(directory / 'scene_spec.json', spec)
                write_json(directory / 'resolved_scene.json', resolved)
                write_json(directory / 'scene_config.json', resolved['omnigibson_config'])
                record_attempt(self.__dict__.setdefault('_scene_memory', {}), directory.name, 'generation',
                               candidate_changes(before_attempt, candidate), 'Compilation passed; runtime still requires verification',
                               directory / 'resolved_scene.json')
                if budget:
                    budget.state.pop('pending_generation', None)
                return candidate, resolved
            except (ValueError, KeyError, TypeError, IndexError) as error:
                record_attempt(self.__dict__.setdefault('_scene_memory', {}), directory.name, 'generation',
                               candidate_changes(before_attempt, patch_base), error, directory / f'generation_error_{attempt}.json')
                write_json(directory / f'generation_error_{attempt}.json', {'error': str(error)})
                if attempt == attempts:
                    raise
                recovery = _needs_full_candidate_recovery(error)
                if recovery:
                    # Do not replay a truncated/invalid response into the next
                    # context window. The last valid patch_base remains the
                    # state authority and the next request must be complete.
                    round_history = []
                else:
                    round_history.extend([{'role':'assistant', 'content':compact_json(response)},
                        {'role':'user', 'content':f'Current round attempt {attempt}: deterministic validation failed: {error}'}])
                retry_feedback = {'validation_error':str(error)}
                if recovery:
                    retry_feedback['response_mode'] = 'full_candidate_only'
                if base_feedback:
                    retry_feedback['repair_request'] = compact_feedback(base_feedback)
                write_json(directory / 'generation_context.json', {'context_mode':'conversation', 'conversation_scope':'round', 'scope':'full',
                    'included_attempts':list(range(1, attempt + 1)), 'retry_after_attempt':attempt, 'reason':str(error)})
                active_feedback = retry_feedback
                messages = generation_messages(reference, scene_id, self.catalog, patch_base,
                    retry_feedback, previous_render, self.profile, full_rules=patch_base is None or recovery,
                    memory=getattr(self, '_scene_memory', None), force_full_candidate=recovery)
                messages[0]['content'] += capacity_rule
                messages.extend(copy.deepcopy(round_history))

    def _audit(self, messages, validator, directory, name, attempts):
        original_messages = copy.deepcopy(messages)
        budget = getattr(self, '_budget', None)
        pending = budget.state.get('pending_audit', {}) if budget else {}
        resume_attempt = pending.get('directory') == str(directory) and pending.get('name') == name
        if resume_attempt:
            messages = original_messages + copy.deepcopy(pending['repair_messages'])
        review_issues = memory_view(getattr(self, '_scene_memory', {}))['issues']
        # All attempts here review the same candidate and evidence. Retain
        # explicit reviews from this audit's earlier format-repair attempts;
        # never import historical verdicts from a different candidate.
        current_reviews = {}
        expected_ids = {issue['id'] for issue in review_issues}
        def retain_reviews(report):
            reviews = report.get('issue_reviews', [])
            if not isinstance(reviews, list) or any(not isinstance(x, dict) for x in reviews):
                return
            ids = [x.get('id') for x in reviews]
            if any(not isinstance(x, str) for x in ids) or len(ids) != len(set(ids)):
                return
            for review in reviews:
                if (review.get('id') in expected_ids
                        and review.get('status') in ('resolved', 'open', 'unconfirmed')
                        and isinstance(review.get('evidence'), str) and review['evidence'].strip()):
                    current_reviews[review['id']] = copy.deepcopy(review)
            report['issue_reviews'] = reviews + [copy.deepcopy(current_reviews[key])
                for key in sorted(current_reviews) if key not in ids]
        if validator is validate_audit:
            write_json(directory / 'audit_memory.json', {'issues': review_issues})
            if resume_attempt:
                for prior in range(1, pending['attempt']):
                    path = directory / f'{name}_attempt_{prior}.json'
                    if path.is_file():
                        prior_report = normalize_audit(load_json(path), getattr(self, 'profile', None))
                        try:
                            validate_audit(prior_report)
                        except ValueError:
                            continue
                        retain_reviews(prior_report)
        for attempt in range(pending['attempt'] if resume_attempt else 1, attempts + 1):
            if budget:
                budget.state['pending_audit'] = {'directory': str(directory), 'name': name,
                    'attempt': attempt, 'repair_messages': copy.deepcopy(messages[len(original_messages):])}
                budget.save()
            try:
                configured_audit_tokens = _token_limit('AUDIT_MAX_OUTPUT_TOKENS', 65536)
                audit_tokens = (configured_audit_tokens if attempt == 1
                                else max(configured_audit_tokens, 131072))
                report = self._complete(self.auditor, messages, audit_tokens,
                                        directory, name, attempt)
            except (RuntimeError, ValueError) as error:
                write_json(directory / f'{name}_error_{attempt}.json', {'error': str(error)})
                if attempt == attempts:
                    raise
                # A truncated audit must not be replayed as assistant content;
                # ask for a compact fresh report so the next response has room
                # for the required JSON envelope and issue evidence.
                messages = copy.deepcopy(original_messages) + [{
                    'role': 'user',
                    'content': (
                        'The previous audit response was incomplete or invalid. '
                        'Return a concise complete JSON audit now. Do not repeat long '
                        'runtime logs or candidate JSON. Include only checks, needs_revision, '
                        'and at most 12 structured_issues with short evidence and corrections. '
                        f'Previous error: {error}')
                }]
                continue
            write_json(directory / f'{name}_attempt_{attempt}.json', report)
            try:
                if validator is validate_audit:
                    report = normalize_audit(report, getattr(self, 'profile', None))
                    validate_audit(report)
                    retain_reviews(report)
                    report = reconcile_audit(report, review_issues)
                validator(report)
                if validator is validate_audit:
                    validate_reviews(report, review_issues)
                write_json(directory / f'{name}.json', report)
                if budget:
                    budget.state.pop('pending_audit', None)
                return report
            except ValueError as error:
                if attempt == attempts:
                    raise
                messages = copy.deepcopy(original_messages) + [{'role': 'assistant', 'content': compact_json(report)},
                             {'role': 'user', 'content': f'Fix audit JSON: {error}. Return the complete report, '
                              'preserving all checks and issue_reviews, not just the corrected entries. '
                              f'Required historical review IDs: {sorted(expected_ids)}'}]

    def _failure(self, reference, directory, stage, error, candidate, attempts):
        expanded = directory / 'expanded_candidate.json'
        generations = list(directory.glob('generation_attempt_*.json'))
        if expanded.is_file():
            candidate = load_json(expanded)
        elif generations:
            last = load_json(max(generations, key=lambda p: int(p.stem.rsplit('_', 1)[1])))
            if isinstance(last, dict) and set(last) == {'patch'} and candidate:
                try:
                    candidate = apply_patch(candidate, last['patch'])
                except (ValueError, KeyError, TypeError):
                    pass
            elif isinstance(last, dict) and set(last) == {'observation', 'scene_spec'}:
                candidate = last
        evidence = {'stage': stage, 'error': str(error), 'candidate': candidate,
                    'validation_errors': [load_json(p) for p in sorted(directory.glob('generation_error_*.json'))]}
        runtime = directory / 'render/runtime_validation.json'
        if runtime.is_file():
            evidence['runtime_validation'] = load_json(runtime)
        for name in ('camera_framing_inputs', 'camera_visibility'):
            path = directory / f'render/{name}.json'
            if path.is_file():
                evidence[name] = load_json(path)
        log = directory / 'render/runtime.log'
        if log.is_file():
            evidence['runtime_log_tail'] = log.read_text(errors='replace')[-12000:]
        write_json(directory / 'tool_failure.json', evidence)
        runtime_failure = evidence.get('runtime_validation', {})
        if runtime_failure.get('error_code') == 'missing_kinematics_states':
            if getattr(self, '_budget', None):
                self._budget.state['status'] = 'blocked_framework'
            raise RuntimeError('Framework state registration failed: ' + runtime_failure.get('error', str(error)))
        if isinstance(error, TransientModelError):
            # Another auditor request cannot diagnose an unavailable endpoint.
            raise error  # RunBudget already exhausted transport retries.
        if getattr(self, '_budget', None):
            self._budget.check()
        # Generation/schema/placement failures are candidate defects. Repeated
        # defects may be revised within the run budget, unlike tool outages.
        if stage != 'generating' and getattr(self, '_budget', None):
            signature = hashlib.sha256(json.dumps([stage, runtime_failure.get('error', str(error))], sort_keys=True).encode()).hexdigest()
            failures = self._budget.state.setdefault('tool_failure_counts', {})
            failures[signature] = failures.get(signature, 0) + 1
            self._budget.check()
            if failures[signature] >= 2:
                raise RuntimeError('Repeated identical tool failure; stopped retrying: ' + runtime_failure.get('error', str(error)))
        evidence['repair_memory'] = memory_view(getattr(self, '_scene_memory', {}))
        report = self._audit(failure_audit_messages(reference, evidence), validate_failure_audit,
                             directory, 'failure_audit', attempts)
        update_findings(self.__dict__.setdefault('_scene_memory', {}), report, directory.name)
        record_attempt(self._scene_memory, directory.name, stage, getattr(self, '_round_changes', {}),
                       error, directory / 'tool_failure.json')
        # Only a previously validated compiled scene can be retried without generation.
        retry = stage == 'rendering' and report['action'] == 'retry'
        return candidate, {'needs_revision': True, 'issues': report['issues'],
                           'failure_audit': report, 'tool_failure': evidence}, retry

    @staticmethod
    def _publish(directory, output):
        for filename in ('input_manifest.json', 'scene_observation.json', 'scene_spec.json', 'resolved_scene.json',
                         'scene_config.json', 'validation.json', 'audit_report.json', 'repair_feedback.json', 'quality.json', 'routing_decision.json'):
            shutil.copy2(directory / filename, output / filename)
        if (directory / 'reaudit_policy_checks.json').is_file():
            shutil.copy2(directory / 'reaudit_policy_checks.json', output / 'reaudit_policy_checks.json')
        shutil.copytree(directory / 'render', output / 'render', dirs_exist_ok=True)
        runtime = load_json(output / 'render/runtime_validation.json')
        runtime['render'] = str(output / 'render/scene.png')
        if (output / 'render/scene_state.json').is_file():
            runtime['scene_state'] = str(output / 'render/scene_state.json')
        write_json(output / 'render/runtime_validation.json', runtime)

    def run(self, image_path, output_dir, *args, **kwargs):
        import fcntl
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        with (output / '.run.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('A generation process already owns this output directory')
            try:
                return self._run(image_path, output, *args, **kwargs)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _run(self, image_path, output_dir, max_revisions=5, generation_attempts=5,
            max_model_calls=48, max_seconds=2400, resume=True, resource_dir=None, synbody_subject=None, cookware_asset=None,
            reaudit_existing=False):
        if not 0 <= max_revisions <= 5 or not 1 <= generation_attempts <= 10:
            raise ValueError('max_revisions must be 0-5 and generation_attempts 1-10')
        reference, output = Path(image_path).resolve(), Path(output_dir).resolve()
        if not reference.is_file():
            raise FileNotFoundError(reference)
        output.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output / 'checkpoint.json'
        prior_checkpoint = load_json(checkpoint_path) if resume and checkpoint_path.is_file() else {}
        existing = None
        if resume and reaudit_existing:
            from .existing_review import published_scene
            existing = published_scene(output, reference, self.profile, prior_checkpoint)
        copy_reference_image(reference, output)
        from .synbody import scene_catalog
        self.catalog, self.asset_search, self._synbody_subject = scene_catalog(
            self.catalog, output, self.profile, resume=resume, selected_subject=synbody_subject,
            selected_cookware=cookware_asset)
        from .render_policy import get_render_settings
        fingerprint = hashlib.sha256(reference.read_bytes() + json.dumps(self.catalog, sort_keys=True).encode()
            + json.dumps(get_render_settings(), sort_keys=True).encode()
            + os.environ.get('HAZARD_EFFECT_PREVIEW', '1').encode()
            + ((Path(__file__).with_name('electrical_hazard.py').read_bytes() + Path(__file__).with_name('faucet_geometry.py').read_bytes()) if self.profile in ('electrical_hazard', 'water_safety') else b'')
            + b'framework-v2' + b''.join(Path(__file__).with_name(name).read_bytes() for name in
                ('multi_agent.py', 'scene_graph.py', 'compiler.py', 'geometry.py', 'compact_layout.py', 'schema.py', 'runtime.py', 'audit.py',
                 'pipeline.py', 'physical_evidence.py', 'robot_support.py', 'floor_support.py', 'scene_query_sync.py', 'support_surface.py', 'support_validation.py', 'fire_support.py', 'framing.py', 'fire_effects.py', 'electrical_effects.py', 'scene_effects.py', 'falling_risk.py', 'falling_effects.py', 'falling_geometry.py', 'falling_support.py', 'water_safety.py', 'water_controls.py', 'water_effects.py', 'hand_risk.py', 'hand_geometry.py', 'hand_effects.py', 'human_risk.py', 'human_effects.py', 'basin_geometry.py', 'hazard_effects.py', 'render_policy.py', 'stove_controls.py', 'prompts.py', 'execution.py',
                 'prompt_context.py', 'round_memory.py', 'context_transport.py', 'token_usage.py', 'model_client.py', 'asset_retrieval.py', 'synbody.py', 'cookware_selection.py', 'knife_workspace.py', 'hazard_preview.py', 'emitter_compat.py', 'checkpoint_restart.py', 'existing_review.py', 'hand_support.py', 'asset_compatibility.py', 'asset_selector.py', 'asset_migration.py', 'asset_runtime_feedback.py', 'hazardarena.py'))
            + json.dumps([self.profile, self.object_budget, self.custom_asset_budget, max_revisions, generation_attempts,
                getattr(self.generator, 'model', None), getattr(self.auditor, 'model', None),
                getattr(self.generator, 'reasoning_effort', None), getattr(self.auditor, 'reasoning_effort', None)], sort_keys=True).encode()).hexdigest()
        checkpoint_path = output / 'checkpoint.json'
        checkpoint = load_json(checkpoint_path) if resume and checkpoint_path.is_file() else {}
        terminal = checkpoint.get('status') in ('failed', 'blocked_framework', 'stagnated', 'revision_limit')
        changed = bool(checkpoint) and checkpoint.get('fingerprint') != fingerprint
        missing_accepted_render = checkpoint.get('status') == 'accepted' and not (output / 'render/scene.png').is_file()
        seed = None
        if checkpoint and (changed or terminal or missing_accepted_render or existing):
            from .checkpoint_restart import archive_incompatible_run, recover_candidate
            seed = recover_candidate(output, checkpoint, reference, self.profile)
            archive = archive_incompatible_run(output, checkpoint, fingerprint,
                reason='Reaudit published scene' if existing else 'Input/catalog/policy changed' if changed else 'Resume stopped or missing-output run',
                action='revalidate_saved_candidate' if seed else 'start_new_session')
            print(f'[resume] Archived previous results to {archive}; '
                  + ('continuing from saved candidate' if seed else 'no compatible candidate; starting new scene'), flush=True)
            checkpoint = {}
            if seed:
                # Current catalog definitions win; retain previously retrieved IDs.
                assets = {asset['id']: asset for asset in self.catalog['assets']}
                for asset in (seed.get('catalog') or {}).get('assets', []):
                    assets.setdefault(asset['id'], asset)
                self.catalog = {**self.catalog, 'assets': list(assets.values())}
                checkpoint.update(candidate=seed['candidate'], feedback=seed['feedback'],
                                  scene_memory=seed['scene_memory'], resume_recompile=seed['recompile'],
                                  resumed_from=seed['source_directory'])
            if existing:
                checkpoint.update(candidate=existing['candidate'], resolved=existing['resolved'],
                                  resume_audit=str(archive), resumed_from=str(archive),
                                  existing_catalog=existing['catalog'], scene_memory={})
                checkpoint.pop('resume_recompile', None)
                checkpoint.pop('feedback', None)
        elif existing:
            from .checkpoint_restart import archive_incompatible_run
            archive = archive_incompatible_run(output, {}, fingerprint,
                reason='Reaudit legacy published scene', action='reaudit_saved_render')
            checkpoint.update(candidate=existing['candidate'], resolved=existing['resolved'],
                              resume_audit=str(archive), resumed_from=str(archive),
                              existing_catalog=existing['catalog'], scene_memory={})
        if checkpoint.get('status') == 'accepted':
            return output / 'render/scene.png'
        if checkpoint.get('session'):
            saved_catalog = Path(checkpoint['session']) / f"round_{checkpoint.get('round', 0):02d}" / 'asset_catalog.json'
            if saved_catalog.is_file():
                assets = {asset['id']: asset for asset in self.catalog['assets']}
                for asset in load_json(saved_catalog).get('assets', []):
                    assets.setdefault(asset['id'], asset)
                self.catalog = {**self.catalog, 'assets': list(assets.values())}
        write_json(output / 'asset_search.json', self.asset_search)
        write_json(output / 'asset_catalog.json', self.catalog)
        session = Path(checkpoint['session']) if checkpoint.get('session') else output / 'multi_runs' / (
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
        session.mkdir(parents=True, exist_ok=True)
        checkpoint.update(fingerprint=fingerprint, session=str(session), status='running')
        checkpoint.pop('error', None)
        self._resources = Path(resource_dir) if resource_dir else Path(__file__).resolve().parents[2] / 'outputs/.resources'
        usage_path = output / 'token_usage.json'
        old_calls = load_json(usage_path).get('calls', []) if usage_path.is_file() else []
        previous_calls = [call for call in old_calls if call.get('session') != str(session)]
        last_usage_signature = None
        def save_checkpoint():
            nonlocal last_usage_signature
            write_json(checkpoint_path, checkpoint)
            calls = checkpoint.get('token_calls', [])
            signature = compact_json(calls)
            if signature == last_usage_signature:
                return
            last_usage_signature = signature
            write_json(usage_path, {'image_path':str(reference), 'current_session':str(session), 'current_run':summarize(calls),
                'all_runs':summarize(previous_calls + calls), 'calls':previous_calls + calls})
            write_csv(output / 'token_usage.csv', previous_calls + calls)
            if calls and calls[-1].get('finished_at'):
                last = calls[-1]
                counts = summarize([last], include_groups=False)['totals']
                display = lambda key: counts[key] if counts[key] is not None else 'unknown'
                print(f"[tokens] {last.get('role')} {last.get('stage')} {last.get('round')} attempt={last.get('attempt')}: "
                      f"input={display('input_tokens')} output={display('output_tokens')} cached_input={display('cached_input_tokens')}", flush=True)
        scene_output_budget = int(os.environ.get('SCENE_MAX_OUTPUT_TOKENS', '600000'))
        if scene_output_budget < 0:
            raise ValueError('SCENE_MAX_OUTPUT_TOKENS must be nonnegative')
        self._budget = RunBudget(checkpoint, save_checkpoint, max_model_calls, max_seconds,
                                 max_output_tokens=scene_output_budget or None)
        scene_id = re.sub(r'[^A-Za-z0-9_]', '_', reference.stem)
        if not scene_id or not scene_id[0].isalpha():
            scene_id = 'scene_' + scene_id
        manifest = {'mode': 'multi-agent', 'agents': ['generator', 'gpt_auditor'],
                    'generator_model': getattr(self.generator, 'model', 'unknown'),
                    'audit_model': getattr(self.auditor, 'model', 'unknown'),
                    'generator_reasoning_effort': getattr(self.generator, 'reasoning_effort', None),
                    'audit_reasoning_effort': getattr(self.auditor, 'reasoning_effort', None),
                    'status': 'running', 'session_directory': str(session), 'image_path': str(reference),
                    'max_rounds': max_revisions + 1,
                    'max_output_tokens': scene_output_budget or None, 'rounds': []}
        if checkpoint.get('manifest'):
            manifest = checkpoint['manifest']
        manifest.pop('error', None)
        checkpoint['manifest'] = manifest
        self._scene_memory = checkpoint.setdefault('scene_memory', {})
        if self.profile == 'human_risk' and self._scene_memory.get('issues'):
            # Old checkpoints may contain an appearance request that is now
            # explicitly outside the editable SynBody asset contract.
            self._scene_memory['issues'] = [issue for issue in self._scene_memory['issues']
                                            if not ignored_audit_issue(issue, self.profile)]
        candidate = checkpoint.get('candidate')
        feedback = checkpoint.get('feedback')
        resolved = checkpoint.get('resolved')
        retry_render = checkpoint.get('retry_render', False)
        previous_directory = Path(checkpoint['previous_directory']) if checkpoint.get('previous_directory') else None
        if feedback and not self._scene_memory:
            update_findings(self._scene_memory, normalize_audit(feedback, self.profile),
                            previous_directory.name if previous_directory else 'previous_run')
        try:
            for index in range(checkpoint.get('round', 0), max_revisions + 1):
                self._budget.check()
                directory = session / f'round_{index:02d}'
                directory.mkdir(exist_ok=True)
                before_round = copy.deepcopy(candidate)
                self._round_changes = load_json(directory / 'candidate_changes.json') if (directory / 'candidate_changes.json').is_file() else None
                stage = 'rendering' if retry_render else 'generating'
                record = {'round': index, 'directory': str(directory), 'status': stage}
                if manifest['rounds'] and manifest['rounds'][-1]['round'] == index:
                    manifest['rounds'][-1] = record
                else:
                    manifest['rounds'].append(record)
                checkpoint['round'] = index
                self._budget.check()
                manifest['status'] = 'running'
                write_json(output / 'multi_manifest.json', manifest)
                write_json(output / 'audit_report.json', {'status': 'not_run', 'round': index})
                write_json(output / 'validation.json', {'status': 'running', 'round': index})
                write_json(directory / 'input_manifest.json', {
                    'scene_id': scene_id, 'image_path': str(reference),
                    'image_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
                    'agents': manifest['agents'], 'generator_model': manifest['generator_model'],
                    'audit_model': manifest['audit_model']})
                print(f'[multi-agent] Round {index}: {stage}', flush=True)
                try:
                    if checkpoint.get('resume_audit'):
                        source = Path(checkpoint['resume_audit'])
                        print('[reaudit] Reviewing saved reference/render before any generation', flush=True)
                        candidate, resolved = checkpoint['candidate'], checkpoint['resolved']
                        from .existing_review import current_policy_checks
                        self.catalog, review_search, policy_errors = current_policy_checks(
                            {'candidate': candidate, 'resolved': resolved, 'catalog': checkpoint.get('existing_catalog')},
                            self.catalog, self.profile, getattr(self, '_synbody_subject', None))
                        self.asset_search['existing_scene_review'] = review_search
                        checkpoint.pop('existing_catalog', None)
                        checkpoint['reaudit_policy_errors'] = policy_errors
                        write_json(directory / 'reaudit_policy_checks.json', {'errors':policy_errors,
                                   'saved_runtime_evidence':True, 'rerendered':False})
                        for filename, value in (('scene_observation.json', candidate['observation']),
                            ('scene_spec.json', candidate['scene_spec']), ('resolved_scene.json', resolved),
                            ('scene_config.json', resolved['omnigibson_config']), ('asset_catalog.json',self.catalog)):
                            write_json(directory / filename, value)
                        shutil.copytree(source / 'render', directory / 'render', dirs_exist_ok=True)
                        checkpoint.pop('resume_audit')
                        checkpoint.update(phase='auditing', candidate=candidate, resolved=resolved)
                        self._budget.check()
                        record['reviewed_existing_scene'] = True
                    elif checkpoint.pop('resume_recompile', False):
                        # Code/catalog changes invalidate execution, not recognition.
                        # Recompile before spending a generator call. Compilation
                        # defects still flow through the normal local repair loop.
                        stage = 'generating'
                        candidate = copy.deepcopy(candidate)
                        observation, spec = candidate['observation'], candidate['scene_spec']
                        observation['object_budget'] = spec['object_budget'] = self.object_budget
                        spec['custom_asset_budget'] = self.custom_asset_budget
                        write_json(directory / 'expanded_candidate.json', candidate)
                        write_json(directory / 'asset_catalog.json', self.catalog)
                        if not generator_simple():
                            validate_observation(observation, profile=self.profile)
                        resolved, _ = compile_candidate(spec, observation, self.catalog, self.profile,
                            validate_kitchen_scene if self.profile == 'kitchen_oil_fire' else None)
                        for filename, value in (('scene_observation.json', observation), ('scene_spec.json', spec),
                                                ('resolved_scene.json', resolved), ('scene_config.json', resolved['omnigibson_config'])):
                            write_json(directory / filename, value)
                        record['resumed_candidate'] = checkpoint['resumed_from']
                    elif checkpoint.get('phase') in ('rendering', 'auditing') and checkpoint.get('round') == index:
                        candidate = {name: load_json(directory / filename) for name, filename in
                            [('observation', 'scene_observation.json'), ('scene_spec', 'scene_spec.json')]}
                        resolved = load_json(directory / 'resolved_scene.json')
                    elif retry_render:
                        for name in ('scene_observation.json', 'scene_spec.json', 'resolved_scene.json', 'scene_config.json'):
                            shutil.copy2(previous_directory / name, directory / name)
                    else:
                        previous_render = (previous_directory / 'render/scene.png'
                            if previous_directory and feedback and 'checks' in feedback else None)
                        candidate, resolved = self._generate(reference, scene_id, directory, candidate, feedback,
                                                             generation_attempts, previous_render)
                    if not (directory / 'reaudit_policy_checks.json').is_file():
                        write_json(directory / 'reaudit_policy_checks.json', {
                            'errors':checkpoint.get('reaudit_policy_errors', []),
                            'source':'current_candidate', 'round':index})
                    if self._round_changes is None:
                        self._round_changes = candidate_changes(before_round, candidate)
                    write_json(directory / 'candidate_changes.json', self._round_changes)
                    write_json(output / 'asset_search.json', self.asset_search)
                    write_json(output / 'asset_catalog.json', self.catalog)
                    stage = record['status'] = 'rendering'
                    write_json(output / 'multi_manifest.json', manifest)
                    if not retry_render and previous_directory and (previous_directory / 'render/runtime_validation.json').is_file():
                        prior_resolved = load_json(previous_directory / 'resolved_scene.json')
                        keys = ('omnigibson_config', 'camera', 'lighting', 'render_settings', 'falling_effects', 'hand_effects', 'human_effects', 'water_effects', 'water_controls', 'stove_controls', 'material_bindings', 'frame_critical_objects', 'frame_context_objects')
                        identical = all(resolved.get(key) == prior_resolved.get(key) for key in keys)
                        verified = load_json(previous_directory / 'render/runtime_validation.json').get('runtime_validation') == 'passed'
                        if identical and verified and (previous_directory / 'audit_report.json').is_file():
                            shutil.copytree(previous_directory / 'render', directory / 'render', dirs_exist_ok=True)
                            checkpoint['phase'] = 'auditing'
                            record['reused_verified_candidate'] = str(previous_directory)
                    if checkpoint.get('phase') != 'auditing':
                        checkpoint.update(phase='rendering', candidate=candidate, resolved=resolved)
                        self._budget.check()
                        with resource_lock(self._resources, 'gpu', self._budget):
                            old_timeout = getattr(self.renderer, 'timeout_s', None)
                            if old_timeout is not None:
                                self.renderer.timeout_s = min(old_timeout, max(0.1, self._budget.remaining()))
                            try:
                                self.renderer(directory / 'resolved_scene.json', directory / 'render')
                            finally:
                                if old_timeout is not None:
                                    self.renderer.timeout_s = old_timeout
                    runtime = load_json(directory / 'render/runtime_validation.json')
                    if runtime.get('runtime_validation') != 'passed' or not (directory / 'render/scene.png').is_file():
                        raise RuntimeError('Simulator did not verify runtime and render; acceptance is forbidden: '
                                           + str(runtime.get('error', runtime.get('runtime_validation', 'missing render'))))
                except TransientModelError as error:
                    record.update(status='model_request_failed',failed_stage=stage,error=str(error))
                    write_json(directory/'model_request_failure.json',{'stage':stage,'error':str(error),
                        'scene_repair_attempted':False})
                    raise  # Transport retries belong to RunBudget, not scene repair rounds.
                except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as error:
                    record.update(status='tool_failed', failed_stage=stage, error=str(error))
                    write_json(directory / 'tool_failure.json', {'stage': stage, 'error': str(error)})
                    if index == max_revisions:
                        raise RuntimeError(f'Autonomous repair budget exhausted after {index + 1} rounds: {error}') from error
                    candidate, feedback, retry_render = self._failure(reference, directory, stage, error, candidate, min(generation_attempts, 3))
                    write_json(directory / 'scene_memory.json', self._scene_memory)
                    write_json(output / 'scene_memory.json', self._scene_memory)
                    write_json(directory / 'repair_feedback.json', feedback)
                    write_json(output / 'repair_feedback.json', feedback)
                    record['status'] = 'needs_revision'
                    previous_directory = directory
                    checkpoint.update(round=index + 1, phase='generating', candidate=candidate, feedback=feedback,
                                      retry_render=retry_render, previous_directory=str(directory))
                    self._budget.check()
                    continue
                checkpoint['phase'] = 'auditing'
                self._budget.check()
                record['status'] = 'auditing'
                write_json(output / 'multi_manifest.json', manifest)
                print(f'[multi-agent] Round {index}: auditor ({self.auditor.model}) comparing reference, render and runtime', flush=True)
                if (directory / 'audit_report.json').is_file() and (
                        (directory / 'audit_memory.json').is_file() or not memory_view(self._scene_memory)['issues']):
                    audit = normalize_audit(load_json(directory / 'audit_report.json'), self.profile)
                    validate_audit(audit)
                    audit_memory = directory / 'audit_memory.json'
                    prior_issues = load_json(audit_memory)['issues'] if audit_memory.is_file() else memory_view(self._scene_memory)['issues']
                    if self.profile == 'human_risk':
                        prior_issues = [issue for issue in prior_issues
                                        if not ignored_audit_issue(issue, self.profile)]
                    audit = reconcile_audit(audit, prior_issues)
                    validate_audit(audit)
                    validate_reviews(audit, prior_issues)
                else:
                    audit = self._audit(attach_memory(audit_messages(reference, directory / 'render/scene.png',
                        candidate['observation'], candidate['scene_spec'], resolved, runtime,
                        policy_errors=checkpoint.get('reaudit_policy_errors')), self._scene_memory,
                        self._round_changes,
                        previous_directory / 'render/scene.png' if previous_directory and (previous_directory / 'render/scene.png').is_file() else None,
                        image_data_url), validate_audit,
                        directory, 'audit_report', min(generation_attempts, 3))
                policy_errors = checkpoint.pop('reaudit_policy_errors', [])
                if policy_errors:
                    from .existing_review import enforce_policy_failures
                    audit = enforce_policy_failures(audit, policy_errors)
                    validate_audit(audit)
                    write_json(directory / 'audit_report.json', audit)
                update_findings(self._scene_memory, audit, directory.name)
                write_json(directory / 'scene_memory.json', self._scene_memory)
                write_json(output / 'scene_memory.json', self._scene_memory)
                self._budget.check()
                routing = route_repairs(audit)
                write_json(directory / 'quality.json', {'grade': ('ablation_pass' if generator_simple() or auditor_simple() else 'visual_only') if not audit['needs_revision'] else 'rejected',
                    'interaction_verified': False, 'capability_limits':routing['capability_limits'], 'limitation': 'Full mesh collision-free IK and action execution are not verified'})
                write_json(directory / 'routing_decision.json', routing)
                feedback = copy.deepcopy(audit)
                feedback['repair_routing'] = routing
                feedback['instruction'] = ('Fix actionable placement, support and visual defects with local patches. '
                    'Preserve truthful capability limits; do not invent IK/contact/execution results.')
                actionable = [item for item in routing['actionable'] if item['severity'] in ('P0', 'P1')]
                retry_render = bool(actionable) and all(item['route'] == 'tool' for item in actionable)
                if policy_errors and all(e['type'] == 'stale_stove_control_mount' for e in policy_errors) \
                        and all(check['passed'] or name == 'stove_controls' for name, check in audit['checks'].items()):
                    # The compiler mapping, not the saved layout, needs repair.
                    checkpoint.update(resume_recompile=True, resumed_from=str(directory))
                    retry_render = False
                accepted = not audit['needs_revision']
                record['status'] = manifest['status'] = 'accepted' if accepted else 'needs_revision'
                write_json(directory / 'repair_feedback.json', feedback)
                write_json(directory / 'validation.json', {'status': record['status'],
                    'static_validation': 'failed' if policy_errors else 'passed', 'runtime_validation': 'passed',
                    'independent_audit': 'accepted' if accepted else 'needs_revision'})
                self._publish(directory, output)
                write_json(output / 'multi_manifest.json', manifest)
                failed_count = sum(not item['passed'] for item in audit['checks'].values())
                score = sum({'P0':100, 'P1':10, 'P2':1}[item['severity']] for item in audit.get('structured_issues', [])) + failed_count
                if score < checkpoint.get('best_score', 999):
                    checkpoint.update(best_score=score, best_directory=str(directory), stagnation=0)
                    shutil.copytree(directory, output / 'best_candidate', dirs_exist_ok=True)
                else:
                    checkpoint['stagnation'] = checkpoint.get('stagnation', 0) + 1
                signature = hashlib.sha256(json.dumps(audit.get('structured_issues', audit['issues']), sort_keys=True).encode()).hexdigest()
                checkpoint['repeated_issues'] = checkpoint.get('repeated_issues', 0) + 1 if checkpoint.get('issue_signature') == signature else 0
                checkpoint['issue_signature'] = signature
                if accepted:
                    checkpoint['status'] = 'accepted'
                    self._budget.check()
                    return output / 'render/scene.png'
                blocked = [item for item in audit.get('structured_issues', [])
                           if item['route'] == 'framework' and item['severity'] in ('P0', 'P1')]
                if blocked and not actionable:
                    checkpoint['status'] = 'blocked_framework'
                    raise RuntimeError('Audit requires framework capability: ' + json.dumps(blocked))
                stagnated = checkpoint.get('repeated_issues', 0) >= 2 or checkpoint.get('stagnation', 0) >= 2
                if stagnated or index == max_revisions:
                    stop_status = 'stagnated' if stagnated else 'revision_limit'
                    message = ('Stopped after repeated non-improving audits' if stagnated
                               else 'Independent audit still needs revision after the autonomous round budget')
                    message += '; best candidate retained for manual editing'
                    best = output / 'best_candidate'
                    best_audit = load_json(best / 'audit_report.json')
                    details = {'status': stop_status, 'manual_review_required': True,
                               'error': message, 'best_score': checkpoint.get('best_score'),
                               'source_directory': checkpoint.get('best_directory'),
                               'stopped_round': index, 'audit_report': best_audit,
                               'last_audit_report': audit}
                    write_json(best / 'error.json', details)
                    checkpoint.update(status=stop_status, error=message,
                                      manual_review_required=True, best_candidate=str(best))
                    manifest.update(status=stop_status, error=message,
                                    manual_review_required=True, best_candidate=str(best))
                    write_json(output / 'multi_manifest.json', manifest)
                    write_json(output / 'validation.json', {
                        'status': stop_status, 'independent_audit': 'needs_revision',
                        'manual_review_required': True, 'error': message,
                        'best_candidate': str(best)})
                    save_checkpoint()
                    print(f'[multi-agent] Stopped: manual editing required; {best / "error.json"}', flush=True)
                    return best / 'render/scene.png'
                previous_directory = directory
                checkpoint.update(round=index + 1, phase='generating', candidate=candidate, feedback=feedback,
                                  resolved=resolved, retry_render=retry_render, previous_directory=str(directory))
                self._budget.check()
        except KeyboardInterrupt:
            checkpoint['status'] = manifest['status'] = 'interrupted'
            write_json(output / 'multi_manifest.json', manifest)
            save_checkpoint()
            raise
        except BudgetExceeded as error:
            checkpoint.update(status='budget_exhausted', error=str(error),
                              budget_stop={'kind': error.kind, 'message': str(error),
                                           'max_calls': max_model_calls, 'max_seconds': max_seconds,
                                           'input_limit': int(os.environ.get('SCENE_CONTEXT_INPUT_LIMIT', '192000'))})
            manifest.update(status='budget_exhausted', error=str(error))
            write_json(output / 'multi_manifest.json', manifest)
            write_json(output / 'validation.json', {'status': 'budget_exhausted', 'resumable': True, 'error': str(error)})
            save_checkpoint()
            raise
        except Exception as error:
            checkpoint.update(status=checkpoint['status'] if checkpoint['status'] in ('blocked_framework', 'stagnated') else 'failed', error=str(error))
            write_json(checkpoint_path, checkpoint)
            manifest.update(status=checkpoint['status'], error=str(error))
            write_json(output / 'multi_manifest.json', manifest)
            write_json(output / 'validation.json', {'status': 'failed', 'error': str(error)})
            raise
