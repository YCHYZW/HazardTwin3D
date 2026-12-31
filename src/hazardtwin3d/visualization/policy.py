"""Opt-in, process-local experimental policy; ordinary entry points stay full."""
from contextvars import ContextVar

MODE = ContextVar('agent_ablation', default='full')


def generator_simple():
    return MODE.get() == 'generator_simple'


def auditor_simple():
    return MODE.get() == 'auditor_simple'


def generation_messages(reference, scene_id, catalog, previous, feedback, previous_render, profile):
    from hazardtwin3d.reconstruction.model_client import image_data_url
    from hazardtwin3d.reconstruction.prompt_context import catalog_summary, compact_json
    from hazardtwin3d.reconstruction.prompts import planning_messages
    # Reuse only the wire-format example, never the planning instructions.
    template = planning_messages({}, catalog, 'generic')[0]['content']
    schema = template.split('Return exactly one JSON object:\n', 1)[1].split('\nPlanning rules:', 1)[0]
    schema = schema.replace('copy from observation', scene_id).replace('copy observed id', 'unique object id')
    schema = schema.replace('"source_observation_id": "same id", ', '')
    system = ('Reconstruct the reference image as a buildable simulation scene using the supplied assets. '
              'Return only {"scene_spec": <complete scene specification>}, including on revisions. '
              'Units are meters, Z is up. The interface is:\n' + schema +
              '\nAvailable assets:\n' + compact_json(catalog_summary(catalog)))
    content = [{'type':'text','text':f'scene_id={scene_id}; scene_profile={profile}'},
               {'type':'image_url','image_url':{'url':image_data_url(reference)}}]
    if previous:
        content.append({'type':'text','text':compact_json({'scene_spec':previous['scene_spec'], 'feedback':feedback})})
    if previous_render:
        content.append({'type':'image_url','image_url':{'url':image_data_url(previous_render)}})
    return [{'role':'system','content':system},{'role':'user','content':content}]


SIMPLE_AUDIT = '''Review whether the reconstruction completes the supplied task using the reference, render and available evidence. Request changes only for substantial problems; minor visual differences are acceptable. Return JSON {"needs_revision":false,"checks":{"overall":{"passed":true,"evidence":"brief reason"}},"issues":[]}. When revision is needed, set overall.passed=false and provide issues with type, objects, severity (P0/P1/P2), route (generator/framework/tool), evidence and correction. Do not claim successful execution when the tool failed.'''
