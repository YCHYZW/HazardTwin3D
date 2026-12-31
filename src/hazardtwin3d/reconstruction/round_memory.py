"""Explicit scene memory; historical verdicts are never current evidence."""
import copy
import hashlib
import json
import math


def candidate_changes(before, after, limit=80):
    """Summarize actual changes, without replaying candidate payloads."""
    changes = []

    def walk(old, new, path):
        if old == new:
            return
        if isinstance(old, dict) and isinstance(new, dict):
            for key in sorted(old.keys() | new.keys()):
                walk(old.get(key), new.get(key), path + '/' + str(key))
        elif isinstance(old, list) and isinstance(new, list) and all(
                isinstance(x, dict) and isinstance(x.get('id'), str) for x in old + new):
            walk({x['id']: x for x in old}, {x['id']: x for x in new}, path)
        else:
            change = {'path': path, 'before_sha256': digest(old), 'after_sha256': digest(new)}
            for name, value in [('before', old), ('after', new)]:
                if len(json.dumps(value, ensure_ascii=False)) <= 240:
                    change[name] = copy.deepcopy(value)
            changes.append(change)

    walk(before, after, '')
    return {'changed_fields': changes[:limit], 'total_changed_fields': len(changes),
            'details_omitted': max(0, len(changes) - limit)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def memory_view(memory):
    """Keep all open findings and recent closed findings; bound process history."""
    issues = memory.get('issues', [])
    return {'issues': copy.deepcopy([x for x in issues if x['status'] != 'resolved'] +
                                   [x for x in issues if x['status'] == 'resolved'][-12:]),
            'repair_attempts': copy.deepcopy(memory.get('repair_attempts', [])[-8:]),
            'verified_checks': copy.deepcopy(memory.get('verified_checks', {})),
            'rule': 'Prior findings are hypotheses to recheck; current candidate and evidence are authoritative.'}


def record_attempt(memory, round_name, stage, changes, result, artifact):
    changes = copy.deepcopy(changes or {})
    fields = changes.get('changed_fields', [])
    changes['changed_fields'] = fields[:12]
    changes['details_omitted'] = max(0, changes.get('total_changed_fields', len(fields)) - 12)
    entry = {'round': round_name, 'stage': stage, 'changes': changes,
             'result': str(result)[:1600], 'artifact': str(artifact)}
    attempts = memory.setdefault('repair_attempts', [])
    if not attempts or attempts[-1] != entry:
        attempts.append(entry)
    del attempts[:-32]


def validate_reviews(report, issues):
    if not issues and 'issue_reviews' not in report:
        return
    reviews = report.get('issue_reviews')
    expected = {x['id'] for x in issues}
    if not isinstance(reviews, list) or any(not isinstance(x, dict) for x in reviews):
        raise ValueError('Return issue_reviews for every supplied historical issue')
    ids = [x.get('id') for x in reviews]
    if any(not isinstance(x, str) for x in ids):
        raise ValueError('Issue review IDs must be strings')
    if len(reviews) != len(expected) or set(ids) != expected:
        raise ValueError('issue_reviews must contain each supplied issue ID exactly once')
    for review in reviews:
        if review.get('status') not in ('resolved', 'open', 'unconfirmed') or not isinstance(
                review.get('evidence'), str) or not review['evidence'].strip():
            raise ValueError('Each issue review needs status resolved/open/unconfirmed and current evidence')
    for finding in report.get('structured_issues', []):
        if finding.get('id') in expected and next(x for x in reviews if x['id'] == finding['id'])['status'] == 'resolved':
            raise ValueError('An issue cannot be both resolved and a current defect')
    placement_types = {'unverified_native_support', 'support_failure', 'invalid_support', 'missing_support',
                       'major_composition_mismatch', 'layout', 'placement'}
    if not report.get('needs_revision') and any(x['status'] != 'resolved' for x in reviews
                                               if next(i for i in issues if i['id'] == x['id']).get('route') != 'framework'
                                               or next(i for i in issues if i['id'] == x['id']).get('type') in placement_types):
        raise ValueError('Acceptance requires resolving or evidentially dismissing prior actionable findings')


def finding_key(finding):
    return digest([finding.get('type'), sorted(finding.get('objects', [])), finding.get('correction')])


def match_finding(finding, historical):
    """Trust explicit IDs first; do not merge distinct defects on the same object."""
    issue_id = finding.get('id')
    if issue_id is not None:
        match = next((x for x in historical if x['id'] == issue_id), None)
        if match is None:
            raise ValueError(f'Unknown historical issue ID {issue_id}; omit id for a new issue')
        return match
    if finding.get('new_issue') is True:
        return None
    exact = [x for x in historical if finding_key(x) == finding_key(finding)]
    if len(exact) == 1:
        return exact[0]
    bucket = [x for x in historical if x.get('type') == finding.get('type') and
              sorted(x.get('objects', [])) == sorted(finding.get('objects', []))]
    same_evidence = [x for x in bucket if x.get('evidence') == finding.get('evidence')]
    if len(same_evidence) == 1:
        return same_evidence[0]
    if bucket and finding.get('objects'):
        raise ValueError('Ambiguous recurring issue for ' + str(finding['objects']) +
                         ': reuse its historical id, or set new_issue=true for a distinct defect')
    return None


def reconcile_audit(report, historical):
    """Make routing/scoring see unresolved reviews, including omitted old defects."""
    result = copy.deepcopy(report)
    findings = result.setdefault('structured_issues', [])
    seen = set()
    for finding in findings:
        match = match_finding(finding, historical)
        if match is not None:
            finding['id'] = match['id']
            if match['id'] in seen:
                raise ValueError(f"Duplicate current issue ID {match['id']}")
            seen.add(match['id'])
    reviews = result.get('issue_reviews', [])
    if not isinstance(reviews, list) or any(not isinstance(x, dict) for x in reviews):
        return result  # validate_reviews reports malformed reviews through the repair loop.
    review_map = {x.get('id'): x for x in reviews if isinstance(x.get('id'), str)}
    for old in historical:
        review = review_map.get(old['id'], {})
        if review.get('status') in ('open', 'unconfirmed') and old['id'] not in seen:
            # Accepted reports may retain non-actionable framework limitations.
            if old.get('route') == 'framework' and not result.get('needs_revision'):
                continue
            item = {key: copy.deepcopy(old[key]) for key in
                    ('id', 'type', 'objects', 'route', 'severity', 'correction') if key in old}
            item['evidence'] = review.get('evidence', '')
            item['carried_from_review'] = True
            findings.append(item)
    result['issues'] = [str(x.get('evidence', '')) + ': ' + str(x.get('correction', '')) for x in findings]
    return result


def update_findings(memory, report, round_name):
    """Only explicit reviews close findings; omitted IDs remain unconfirmed."""
    issues = memory.setdefault('issues', [])
    historical = copy.deepcopy(issues)
    reviews = {x['id']: x for x in report.get('issue_reviews', [])} if 'checks' in report else {}
    for name, check in report.get('checks', {}).items():
        memory.setdefault('verified_checks', {})[name] = {**copy.deepcopy(check), 'round': round_name}
    for issue in issues:
        if issue['id'] in reviews:
            issue.update(status=reviews[issue['id']]['status'], review_evidence=reviews[issue['id']]['evidence'],
                         reviewed_round=round_name)
        elif issue['status'] != 'resolved':
            issue['status'] = 'unconfirmed'
    findings = report.get('structured_issues') or [
        {'type': 'tool_failure' if 'action' in report else 'scene', 'objects': [], 'route': 'generator',
         'severity': 'P1', 'evidence': x, 'correction': x} for x in report.get('issues', [])]
    for finding in findings:
        key = finding_key(finding)
        match = match_finding(finding, historical)
        existing = next((x for x in issues if match is not None and x['id'] == match['id']), None)
        if existing is None:
            existing = next((x for x in issues if finding_key(x) == key), None)
        if existing is None:
            existing = {'id': 'F' + str(memory.get('next_issue', 1)).zfill(3), 'key': key,
                        'first_round': round_name}
            memory['next_issue'] = memory.get('next_issue', 1) + 1
            issues.append(existing)
        existing.update({k: copy.deepcopy(v) for k, v in finding.items() if k != 'id'})
        existing.update(status='open', last_round=round_name, key=key)


def attach_memory(messages, memory, changes=None, previous_render=None, image_encoder=None):
    result = copy.deepcopy(messages)
    view = memory_view(memory)
    if not view['issues'] and not view['repair_attempts'] and not view['verified_checks'] and changes is None:
        return result
    result[0]['content'] += (
        '\nSCENE MEMORY: independently perform every current check, then recheck EVERY supplied historical '
        'issue, including resolved ones for regressions. Return issue_reviews=[{id,status,evidence}], '
        'status resolved/open/unconfirmed. Cite current image/artifact evidence, not generator claims. '
        'Keep historical IDs on recurring structured issues; omit id for new issues. '
        'For a distinct new defect with the same type and objects as an old issue, set new_issue=true. '
        'Old verdicts are not proof. '
        'An unconfirmed actionable issue cannot be silently accepted. Inspect changed fields for new defects.')
    content = result[1]['content']
    content.append({'type': 'text', 'text': 'SCENE MEMORY AND ACTUAL CHANGE SUMMARY:\n' + json.dumps(
        {'memory': view, 'candidate_changes': changes}, ensure_ascii=False, separators=(',', ':'))})
    if previous_render is not None and image_encoder is not None:
        content.extend([{'type': 'text', 'text': 'IMAGE 3: PREVIOUS RENDER, comparison evidence only; acceptance uses IMAGE 2.'},
                        {'type': 'image_url', 'image_url': {'url': image_encoder(previous_render), 'detail': 'high'}}])
    return result


def estimate_input(messages):
    """Conservative local heuristic, NOT an exact provider token count."""
    size = 256
    for message in messages:
        content = message.get('content', '')
        if isinstance(content, str):
            size += math.ceil(len(content.encode()) / 2) + 32
        else:
            for part in content:
                if part.get('type') == 'image_url':
                    size += 8192  # Reserve image tokens without counting base64 as text.
                else:
                    size += math.ceil(len(json.dumps(part, ensure_ascii=False).encode()) / 2) + 32
    return size
