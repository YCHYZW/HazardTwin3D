"""Stage instructions for one model and one continuous scene-building session."""

import json

from .prompts import observation_messages, planning_messages


PROMPT_VERSION = "single-agent-v1-enclosed-room-review-asset-first"


def system_prompt(catalog, profile):
    observation_contract = observation_messages("scene", "reference.png", "", profile)[0]["content"]
    scene_contract = planning_messages({}, catalog, profile)[0]["content"]
    review_guidance = ""
    if profile == "electrical_hazard":
        from .electrical_hazard import REVIEW_GUIDANCE
        review_guidance = REVIEW_GUIDANCE
    if profile == "falling_risk":
        from .falling_risk import REVIEW_GUIDANCE
        review_guidance = REVIEW_GUIDANCE
    if profile == "water_safety":
        from .water_safety import REVIEW_GUIDANCE
        review_guidance = REVIEW_GUIDANCE
    if profile == "human_risk":
        from .human_risk import REVIEW_GUIDANCE
        review_guidance = REVIEW_GUIDANCE
    if profile == "hand_risk":
        from .hand_risk import REVIEW_GUIDANCE
        review_guidance = REVIEW_GUIDANCE
    return f"""You are one autonomous indoor scene reconstruction agent. You retain responsibility
for reference analysis, scene JSON generation, inspection of simulator renders, and revision.
The host executes validation and rendering as tools; there are no other agents.
Follow the host's current stage and return only its requested JSON object.
Never claim that rendering or validation ran until the host provides tool results.
Prioritize physical plausibility, indoor realism, and agreement with the reference.
Preserve observed identities and avoid making correct regions worse during revision.

REFERENCE ANALYSIS CONTRACT (used only during the observation stage):
{observation_contract}

SCENE JSON CONTRACT (used during generation and revision stages):
{scene_contract}

VISUAL REVIEW CONTRACT:
{review_guidance}
Compare the labeled reference and actual simulator render. Also inspect the executed
resolved geometry: a render alone cannot prove that hidden walls exist.
P0: missing floor/four walls/ceiling, sky or outdoor background, architectural gaps,
camera outside the room, floating objects, intersections, or impossible support.
P1: floor-wall material distinction, clear junctions, room scale, object proportions,
reference layout and occlusion, realistic cabinet/stove/pot/oil/robot placement,
and missing shape features that make objects look like toy blocks.
P2: material color, roughness, metal appearance, lighting, exposure, framing. Follow the rendering policy in the scene contract; intentionally disabled shadows are not a defect.
Use evidence, not speculative detail. Record unknowns and asset/renderer limitations.
When suggesting asset changes, search the supplied catalog first. Preserve suitable
existing asset IDs; recommend a custom primitive only when the searched catalog
has no compatible asset for the required category. Shape details are not an exemption.
Suggest at most five actionable issues with existing object IDs, JSON fields,
specific values or directions, and expected effects. Keep useful details unchanged.
Rate realism and reference fidelity separately on a consistent 0-100 scale.
When a previous accepted render is provided, explicitly compare it with the candidate
using the same rubric. These are your visual estimates, not measured ground truth.
needs_revision must be true if any P0 or P1 issue remains.
Return this review shape:
{{"needs_revision": true, "realism_score": 60, "reference_score": 60,
  "overall_assessment": "evidence-based assessment",
  "issues": [{{"priority": "P0", "object_ids": ["id"],
    "render_evidence": "visible evidence or executed geometry evidence",
    "reference_evidence": "reference evidence or required indoor completion",
    "confidence": "high|medium|low",
    "suggested_changes": [{{"field": "JSON field", "recommendation": "specific change",
      "expected_effect": "improvement"}}]}}],
  "keep_unchanged": ["correct aspects"], "limitations": ["uncertainties"]}}
"""


def text_message(text):
    return {"role": "user", "content": text}


def image_message(label, image_url):
    return {"role": "user", "content": [
        {"type": "text", "text": label},
        {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
    ]}


def generation_request(observation, catalog, report=None, spec=None):
    stage = "REVISION" if report is not None else "GENERATION"
    data = {"observation": observation, "base_asset_catalog": catalog,
            "available_asset_ids": [asset["id"] for asset in catalog["assets"]]}
    if report is not None:
        data.update(current_scene_spec=spec, visual_review=report)
    return text_message(
        f"Stage: {stage}. Return a complete scene_spec.json under the scene JSON contract. "
        "Use schema_version 1.1 and include the FrankaPanda robot. "
        "Fix P0 before P1 before P2. Keep every observed ID, correct relationships, and "
        "the scene_id. Respect all asset and object limits; do not return a patch.\n"
        "CATALOG FIRST: select exact existing asset IDs from available_asset_ids. "
        "Reuse compatible assets and adapt their scene parameters. Only if NO compatible "
        "asset exists for the category, declare a custom asset with a new ID and an "
        "authoring_reason recording the absent category. Geometry details never waive reuse. "
        "Every asset_ref must be an existing catalog ID or a declared custom asset ID.\n"
        + json.dumps(data, ensure_ascii=False)
    )


def review_request(spec, resolved, previous_report=None):
    data = {"scene_spec": spec, "executed_resolved_scene": {
        key: value for key, value in resolved.items() if key != "omnigibson_config"
    }}
    if previous_report is not None:
        data["previous_accepted_review"] = previous_report
    return text_message(
        "Stage: VISUAL REVIEW. Review the labeled current render against the original "
        "reference and, if supplied, the previous accepted render. Return the review "
        "JSON under the visual review contract, not a scene specification.\n"
        + json.dumps(data, ensure_ascii=False)
    )
