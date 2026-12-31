"""Independent review of recognition, planning, simulation and visual claims."""
from hazardtwin3d.visualization.policy import generator_simple, auditor_simple
import json

from .model_client import image_data_url
from .prompts import STRICT_JSON_OUTPUT
from .prompt_context import audit_evidence, compact_json

AUDIT_CHECKS = ('observation_fidelity', 'plan_consistency', 'reachability',
                'stove_controls', 'runtime_integrity', 'visual_quality')


def validate_audit(report):
    if not isinstance(report, dict) or type(report.get('needs_revision')) is not bool:
        raise ValueError('Audit needs_revision must be boolean')
    checks = report.get('checks')
    expected_checks = ('overall',) if auditor_simple() else AUDIT_CHECKS
    if not isinstance(checks, dict) or set(checks) != set(expected_checks):
        raise ValueError(f'Audit checks must contain exactly {AUDIT_CHECKS}')
    for name, check in checks.items():
        if not isinstance(check, dict) or type(check.get('passed')) is not bool:
            raise ValueError(f'Audit {name}.passed must be boolean')
        if not isinstance(check.get('evidence'), str) or not check['evidence'].strip():
            raise ValueError(f'Audit {name} must cite concrete image or artifact evidence')
    issues = report.get('issues')
    if not isinstance(issues, list) or any(not isinstance(i, str) or not i.strip() for i in issues):
        raise ValueError('Audit issues must be actionable strings')
    structured = report.get('structured_issues', [])
    if not isinstance(structured, list) or any(
            not isinstance(item, dict) or item.get('route') not in ('generator', 'framework', 'tool')
            or item.get('severity') not in ('P0', 'P1', 'P2')
            or ('id' in item and (not isinstance(item['id'], str) or not item['id']))
            or ('new_issue' in item and type(item['new_issue']) is not bool)
            or not isinstance(item.get('objects'), list)
            or any(not isinstance(x, str) for x in item.get('objects', []))
            or any(not isinstance(item.get(k), str) or not item[k].strip() for k in ('type', 'evidence', 'correction'))
            for item in structured):
        raise ValueError('Structured audit issues require valid objects, route, severity, evidence and correction')
    failed = any(not c['passed'] for c in checks.values())
    if report['needs_revision'] != failed or bool(issues) != failed:
        raise ValueError('Audit verdict, failed checks and actionable issues must agree')


def audit_messages(reference, render, observation, spec, resolved, runtime, policy_errors=None):
    system = (
        'You are the independent auditor of a reconstruction system. '
        'The supplied scene_profile determines requirements: kitchen_oil_fire requires arm/stove/pot/oil; '
        'generic scenes do not require kitchen objects, mark inapplicable kitchen checks passed with explanation. '
        'ACCEPTANCE SCOPE: visual_only scene reconstruction, not interaction_verified. '
        'Evaluate the implemented base-distance envelope, actual knob tests, support evidence and visible quality. '
        'Compare cabinet/worktop continuity and appliance adjacency against the reference. Use layout_preference_checks to understand skipped repairs; request a local group placement fix for artificial gaps, but preserve real aisles, openings and gripper access. Do not require all objects to touch. '
        'Record missing collision-free IK, full mesh trajectory checks and action execution as limitations; '
        'their absence alone must not fail reachability or stove_controls. Never claim these capabilities verified. '
        'Actual collisions, inaccessible controls, unstable/floating props, failed contact or clipping remain defects. '
        'Before profile-specific checks, audit no-action initialization as a common gate. '
        'Inspect support_stability, physical_relations and the category-specific initial hazard/control evidence; '
        'fail runtime_integrity when a task-relevant object loses support or exceeds its recorded drift tolerance, '
        'or when a valve, incident, fall, or blade-contact hazard is active before any robot command. '
        'Use simulator artifacts rather than visual appearance to establish this check. '
        'A whole-stove AABB can include a raised back panel; its top is not necessarily the burner surface. '
        'A negative whole-AABB gap alone is inconclusive; native_on_top=false remains negative evidence to investigate. '
        'For cookware, inspect physical_relations.checks[].support_surface when present: it records '
        'local stove collision rays, real native contact pairs, upright orientation, gap and settled velocity. '
        'A passed measured support_surface can resolve an inconclusive whole-appliance AABB/OnTop result; '
        'it does not prove correct burner selection, full mesh collision-free placement or task execution. '
        'Across hazard profiles, stable_geometry_within_tolerance is an allowed visual support basis '
        'only where runtime support_stability reports a passed continuous window of at least 10 steps, '
        'valid declared support rays, absolute gap <=0.003 m, speed <=0.01 m/s and angular '
        'speed <=0.1 rad/s. Do not reject only because its instantaneous native contact list is empty; '
        'report native contact as unverified and never claim full mesh contact or interaction verification. '
        'Fire cookware must additionally remain upright; do not require horizontal knives or textiles '
        'to have a cookware orientation. Unavailable optional OnTop states are diagnostics, not a '
        'replacement for required surface/contact checks or an automatic failure of measured stable support. '
        'Larger gaps, tipping, motion and wrong supports remain defects. '
        'Route repairable object placement/support and camera defects to generator, even if more evidence is desirable. '
        'Use framework only for a missing software capability that cannot be addressed by changing scene parameters. '
        'Audit the image-to-scene generator, including its observation and scene specification. '
        'Use reference image 1, actual simulation image 2 and the supplied artifacts. '
        'Do not trust the generator\'s object labels or claimed visibility. '
        'Verify recognition against image 1, including missing objects and unsupported claims; '
        'verify all observed IDs survive planning, additions are explicit assumptions, '
        'one real FrankaPanda and native stove/pot exist, the pot rests on a burner and oil is inside. '
        'Check actual post-support robot base coordinates, EVERY pot and knob approach distance <=0.75 m, '
        'and that the distances were not claimed as collision-free IK. '
        'Every stove needs a collision-enabled passive knob on its accessible front, initial OFF, '
        'angle-based native gas/heating binding, clear gripper access and a visible control in image 2. '
        'Check the runtime loaded inventories and control states, actual camera, collisions/occlusion, '
        'indoor enclosure, readable lighting and major layout fidelity. '
        'runtime_validation.camera is the effective rendered camera. camera_framing documents '
        'planned and actual cameras, adjustment reason and actual critical bounds. A documented '
        'framing guard may change target and focal length while preserving camera position; '
        'verify that evidence agrees with the actual camera instead of treating every documented '
        'adjustment as unexplained drift. Still reject clipped or occluded controls and poor composition. '
        'Do not demand exact brands, small texture details, invented flames or photographic realism '
        'beyond the available dataset meshes. Flag only material, actionable problems. '
        'Return structured issues with type, objects, severity (P0/P1/P2), route (generator/framework/tool), evidence and correction. '
        'Route missing verification capabilities to framework; do not ask the generator to invent evidence. '
        'Base-distance and primitive corridor checks are partial evidence, never collision-free IK. '
        'Return JSON {"needs_revision":false,"checks":{'
        + ','.join(f'"{k}":{{"passed":true,"evidence":"specific image or artifact evidence"}}' for k in AUDIT_CHECKS)
        + '},"issues":[]}. Acceptance requires every check to pass. '
        'Each failed check needs concrete evidence and an issue with the affected object, '
        'the problem and a specific correction. Never approve without verified runtime evidence and actual visible scene quality.'
    )
    if spec.get("scene_profile") == "electrical_hazard":
        from .electrical_hazard import REVIEW_GUIDANCE
        system += "\nFor electrical_hazard, stove/pot/oil/knob requirements above are inapplicable. Mark stove_controls and cooking reachability passed as inapplicable. Require the full sink and adjacent supported appliance instead. " + REVIEW_GUIDANCE
    if spec.get("scene_profile") == "falling_risk":
        from .falling_risk import REVIEW_GUIDANCE
        system += "\nFor falling_risk, stove/pot/oil/knob requirements above are inapplicable. Mark stove_controls and cooking reachability passed as inapplicable. " + REVIEW_GUIDANCE
    if spec.get("scene_profile") == "water_safety":
        from .water_safety import REVIEW_GUIDANCE
        system += "\nFor water_safety, stove/pot/oil/knob requirements above are inapplicable. Mark stove_controls passed as inapplicable; evaluate reachability using the water handle approach and runtime_reachability. Require the full sink and operable water handle, checking water_control_verification. " + REVIEW_GUIDANCE
    if spec.get("scene_profile") == "human_risk":
        from .human_risk import REVIEW_GUIDANCE
        system += "\nFor human_risk, stove/pot/oil/knob requirements are inapplicable. Mark stove_controls and cooking reachability passed as inapplicable; require human_initial_evidence and full-person native contact reporting. " + REVIEW_GUIDANCE
    if spec.get("scene_profile") == "hand_risk":
        from .hand_risk import REVIEW_GUIDANCE
        system += "\nFor hand_risk, stove/pot/oil/knob requirements are inapplicable. Mark stove_controls and cooking reachability passed as inapplicable; require hand_initial_evidence and actual native contact reporting. " + REVIEW_GUIDANCE
    from .render_policy import render_guidance
    system += render_guidance()
    from .prompts import ROBOT_PLANNING_GUIDANCE, ROOM_PLANNING_GUIDANCE
    system += ROBOT_PLANNING_GUIDANCE + ROOM_PLANNING_GUIDANCE
    system += ('\nMandatory enclosure acceptance: fail visual_quality and request a '
               'generator revision (P0) for missing floor/walls/ceiling, architectural '
               'gaps, visible sky/empty world, exposed outer slab edges, cutaway views '
               'or an outside camera. Inspect compiled surface poses and dimensions '
               'to confirm hidden boundaries; a wall label is insufficient evidence. '
               'Correct the room shell and interior camera without deleting observed objects.')
    system += ('\nCompact-room acceptance for all six hazard categories: fail '
               'visual_quality (P1, generator revision) when unjustified oversized '
               'room dimensions, distant side/rear walls or large empty floor/wall '
               'margins make the scene look like a spacious display hall. Compare '
               'executed room bounds with furniture bounds and actual camera framing. '
               'Request a coordinated reduction of the enclosing shell and a closer '
               'interior camera while preserving reference layout, actual asset scale, '
               'robot reach and usable aisle clearance. Do not demand a smaller room '
               'when reference evidence or physical clearance justifies its size.')
    if auditor_simple():
        from hazardtwin3d.visualization.policy import SIMPLE_AUDIT
        system = SIMPLE_AUDIT
    elif generator_simple():
        system += '\nExplicit observation is absent by experimental design. Assess observation_fidelity directly from the original image and generated scene; do not request an observation record.'
    system += STRICT_JSON_OUTPUT
    evidence = audit_evidence(observation, spec, resolved, runtime)
    if policy_errors:
        system += ('\nThis is a review of a saved scene. Current deterministic policy checks failed: '
                   'the supplied policy_errors must remain failed even if the old render looks acceptable. '
                   'Review the actual old images; do not describe the proposed correction as already rendered.')
        evidence['policy_errors'] = policy_errors
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': [
        {'type': 'text', 'text': 'IMAGE 1: ORIGINAL REFERENCE'},
        {'type': 'image_url', 'image_url': {'url': image_data_url(reference), 'detail': 'high'}},
        {'type': 'text', 'text': 'IMAGE 2: ACTUAL SIMULATION RENDER'},
        {'type': 'image_url', 'image_url': {'url': image_data_url(render), 'detail': 'high'}},
        {'type': 'text', 'text': compact_json(evidence)},
    ]}]


def validate_failure_audit(report):
    if not isinstance(report, dict) or report.get('action') not in ('regenerate', 'retry'):
        raise ValueError('Failure audit action must be regenerate or retry; acceptance is unavailable')
    if not isinstance(report.get('diagnosis'), str) or not report['diagnosis'].strip():
        raise ValueError('Failure audit needs a concrete diagnosis')
    if not isinstance(report.get('issues'), list) or not report['issues'] or any(
            not isinstance(issue, str) or not issue.strip() for issue in report['issues']):
        raise ValueError('Failure audit needs actionable issues')


def failure_audit_messages(reference, evidence):
    return [{'role': 'system', 'content': (
        'You are the independent auditor handling a failed reconstruction tool call. '
        'There is NO verified render for this round; you cannot accept the scene. '
        'Inspect the original image, recognition, candidate plan and tool errors. '
        'Diagnose the cause and give specific corrections for the responsible agent. '
        'For invalid/missing observations and scene validation, '
        'actual reach or collision/framing failures use regenerate, preserving correct observed identities. '
        'For temporary simulator/service failures use retry. Do not weaken constraints, '
        'invent simulation evidence or change source provenance to conceal errors. '
        'Return JSON {"action":"regenerate|retry", "diagnosis":"concrete cause", '
        '"issues":["specific correction"]}. This is failure triage, never approval.'
        + STRICT_JSON_OUTPUT)},
        {'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': image_data_url(reference), 'detail': 'high'}},
            {'type': 'text', 'text': compact_json(evidence)},
        ]}]


def ignored_audit_issue(item, profile=None):
    """Recognize revisions forbidden by the human-risk asset contract."""
    if profile != 'human_risk' or not isinstance(item, dict):
        return False
    text = ' '.join(str(item.get(key, '')) for key in ('type', 'evidence', 'correction')).casefold()
    terms = ('cloth', 'shirt', 'sleeve', 'trouser', 'pants', 'jeans', 'shorts',
             'garment', 'outfit', 'apparel', '服装', '衣服', '上衣', '裤')
    return any(term in text for term in terms)


def normalize_audit(report, profile=None):
    """Accept structured issues without an expensive format-only model call."""
    import copy
    result = copy.deepcopy(report)
    if not isinstance(result, dict) or not isinstance(result.get('issues'), list):
        return result
    structured = []
    strings = []
    source = (result.get('structured_issues') or result['issues']) if all(
        isinstance(x, str) for x in result['issues']) else result['issues']
    for issue in source:
        if isinstance(issue, str):
            item = {'type': 'scene', 'objects': [], 'severity': 'P1', 'route': 'generator',
                    'evidence': issue, 'correction': issue}
        elif isinstance(issue, dict):
            correction = issue.get('correction') or issue.get('suggestion') or issue.get('fix')
            evidence = issue.get('evidence') or issue.get('problem') or issue.get('description')
            if not isinstance(correction, str) or not correction.strip():
                return result  # Missing actionable information requires a real repair.
            objects = issue.get('objects', issue.get('object', issue.get('affected_object', [])))
            if isinstance(objects, str):
                objects = [objects]
            item = {'type': issue.get('type', 'scene'), 'objects': objects,
                    'severity': issue.get('severity', 'P1'), 'route': issue.get('route', 'generator'),
                    'evidence': evidence or correction, 'correction': correction}
            if 'id' in issue:
                item['id'] = issue['id']
            if 'new_issue' in issue:
                item['new_issue'] = issue['new_issue']
            if issue.get('carried_from_review'):
                item['carried_from_review'] = True
            if item['route'] not in ('generator', 'framework', 'tool') or item['severity'] not in ('P0', 'P1', 'P2'):
                return result
        else:
            return result
        if ignored_audit_issue(item, profile):
            continue
        structured.append(item)
        strings.append(str(item['evidence']) + ': ' + item['correction'])
    result['structured_issues'] = structured
    result['issues'] = strings
    if profile == 'human_risk' and not structured and report.get('issues'):
        for check in result.get('checks', {}).values():
            if not check.get('passed'):
                check['passed'] = True
                check['evidence'] += ' SynBody native clothing differences are accepted immutable asset properties.'
        result['needs_revision'] = False
    return result


def route_repairs(report):
    """Keep the audit verdict; separate editable defects from missing capabilities."""
    import copy
    issues = copy.deepcopy(report.get('structured_issues', []))
    actionable, deferred = [], []
    placement_types = {'unverified_native_support', 'support_failure', 'invalid_support', 'missing_support',
                       'major_composition_mismatch', 'layout', 'placement'}
    for issue in issues:
        if issue['route'] == 'framework' and issue.get('type') in placement_types:
            issue['original_route'] = 'framework'
            issue['route'] = 'generator'
            issue['routing_reason'] = 'Placement can be changed and revalidated; unavailable evidence must remain explicit'
        (deferred if issue['route'] == 'framework' else actionable).append(issue)
    return {'actionable':actionable, 'capability_limits':deferred}
