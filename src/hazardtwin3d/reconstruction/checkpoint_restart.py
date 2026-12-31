"""Archive incompatible active results without discarding per-round history."""
import shutil
import copy
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from .io import write_json, load_json


def recover_candidate(output, checkpoint, reference, profile):
    """Recover declarative work, never stale runtime/audit acceptance.

    Legacy checkpoints have no independent input identity. Their per-round
    manifest supplies the image digest, so code upgrades can still reuse them.
    """
    directory = Path(checkpoint.get('session', output)) / f"round_{checkpoint.get('round', 0):02d}"
    if not (directory / 'input_manifest.json').is_file():
        return None
    identity = load_json(directory / 'input_manifest.json')
    if identity.get('image_sha256') != hashlib.sha256(reference.read_bytes()).hexdigest():
        return None
    candidate = copy.deepcopy(checkpoint.get('candidate'))
    compiled_pair = all((directory / name).is_file() for name in ('scene_observation.json', 'scene_spec.json'))
    if compiled_pair and checkpoint.get('phase') in ('rendering', 'auditing'):
        candidate = {'observation': load_json(directory / 'scene_observation.json'),
                     'scene_spec': load_json(directory / 'scene_spec.json')}
    elif (directory / 'expanded_candidate.json').is_file():
        candidate = load_json(directory / 'expanded_candidate.json')
    if not isinstance(candidate, dict) or not all(isinstance(candidate.get(k), dict)
                                                for k in ('observation', 'scene_spec')):
        return None
    if candidate['scene_spec'].get('scene_profile') != profile:
        return None
    feedback_path = directory / 'repair_feedback.json'
    feedback = load_json(feedback_path) if feedback_path.is_file() else copy.deepcopy(checkpoint.get('feedback'))
    if checkpoint.get('error'):
        feedback = dict(feedback or {}, previous_run_error=checkpoint['error'])
    catalog_path = directory / 'asset_catalog.json'
    if not catalog_path.is_file():
        # Render-only retries copy the scene, but older runners did not copy
        # the retrieved catalog. Recover it from the preceding generation.
        catalog_path = next((path for path in sorted(directory.parent.glob('round_*/asset_catalog.json'), reverse=True)
                             if path.parent.name <= directory.name), catalog_path)
    catalog = load_json(catalog_path) if catalog_path.is_file() else None
    return {'candidate': candidate, 'feedback': feedback,
            'scene_memory': copy.deepcopy(checkpoint.get('scene_memory', {})),
            'catalog': catalog, 'source_directory': str(directory),
            'recompile': checkpoint.get('phase') in ('rendering', 'auditing')
                         and checkpoint.get('status') not in ('stagnated', 'revision_limit')}


def archive_incompatible_run(output, checkpoint, fingerprint, reason='Input/catalog/policy changed',
                             action='start_new_session'):
    archive = output / 'incompatible_runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    archive.mkdir(parents=True)
    write_json(archive / 'restart_reason.json', {
        'reason': reason, 'old_fingerprint': checkpoint.get('fingerprint'),
        'new_fingerprint': fingerprint, 'previous_session': checkpoint.get('session'),
        'previous_status': checkpoint.get('status'), 'action': action})
    # Leave multi_runs and cumulative usage in place. Move published results so a
    # stopped new run cannot appear successful merely because an old image exists.
    for name in ('render', 'best_candidate', 'validation.json', 'multi_manifest.json',
                 'audit_report.json', 'quality.json', 'routing_decision.json', 'input_manifest.json',
                 'asset_catalog.json', 'asset_search.json', 'reaudit_policy_checks.json',
                 'asset_review.json',
                 'scene_memory.json', 'repair_feedback.json', 'scene_observation.json',
                 'scene_spec.json', 'resolved_scene.json', 'scene_config.json'):
        source = output / name
        if source.exists():
            shutil.move(str(source), str(archive / name))
    for name in ('token_usage.json', 'token_usage.csv'):
        if (output / name).is_file():
            shutil.copy2(output / name, archive / name)
    # Last: if archival fails earlier, the old checkpoint remains recoverable.
    if (output / 'checkpoint.json').is_file():
        shutil.move(str(output / 'checkpoint.json'), str(archive / 'checkpoint.json'))
    return archive
