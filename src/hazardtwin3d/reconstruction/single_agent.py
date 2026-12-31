"""One persistent model session orchestrating validated JSON, rendering and review."""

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

from .compiler import compile_scene
from .io import copy_reference_image, load_json, write_json
from .model_client import image_data_url
from .pipeline import normalize_scenario_additions, write_observation_review
from .prompts import SCENE_PROFILES
from .schema import effective_asset_catalog, validate_asset_catalog, validate_observation, validate_scene_spec
from .single_agent_prompts import (
    PROMPT_VERSION, generation_request, image_message, review_request, system_prompt, text_message,
)


class SubprocessRenderer:
    """Use the simulator's Python environment without loading it into the agent."""

    def __init__(self, python, timeout_s=600):
        self.python = str(python)
        self.timeout_s = timeout_s

    def __call__(self, resolved_path, output_dir):
        from .execution import RunBudget,resource_lock
        resources=Path(os.environ.get('DIGITAL_COUSINS_RESOURCE_DIR',str(Path(__file__).resolve().parents[2]/'outputs/.resources')))
        budget=RunBudget({},lambda:None,max_seconds=self.timeout_s)
        with resource_lock(resources,'gpu-render',budget):
            self._render(resolved_path,output_dir,max(.1,budget.remaining()))

    def _render(self,resolved_path,output_dir,timeout_s):
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [self.python, "-m", "hazardtwin3d.reconstruction.runtime",
                   "--resolved-scene", str(resolved_path), "--output-dir", str(output_dir)]
        with (output_dir / "runtime.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout_s, check=True)


def validate_review(report, object_ids):
    if not isinstance(report, dict) or type(report.get("needs_revision")) is not bool:
        raise ValueError("review.needs_revision must be a boolean")
    for key in ("realism_score", "reference_score"):
        value = report.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"review.{key} must be a finite number between 0 and 100")
    if not isinstance(report.get("overall_assessment"), str):
        raise ValueError("review.overall_assessment must be text")
    issues = report.get("issues")
    if not isinstance(issues, list) or len(issues) > 5:
        raise ValueError("review.issues must be a list of at most five issues")
    for issue in issues:
        if not isinstance(issue, dict) or issue.get("priority") not in ("P0", "P1", "P2"):
            raise ValueError("review issue priority must be P0, P1 or P2")
        ids = issue.get("object_ids")
        if not isinstance(ids, list) or any(not isinstance(i, str) or i not in object_ids for i in ids):
            raise ValueError("review issue references an unknown object")
        for key in ("render_evidence", "reference_evidence"):
            if not isinstance(issue.get(key), str) or not issue[key].strip():
                raise ValueError(f"review issue {key} must include evidence")
        if issue.get("confidence") not in ("high", "medium", "low"):
            raise ValueError("review issue confidence must be high, medium or low")
        changes = issue.get("suggested_changes")
        if not isinstance(changes, list) or not changes:
            raise ValueError("review issue must have actionable suggested_changes")
        for change in changes:
            if not isinstance(change, dict) or any(
                not isinstance(change.get(key), str) or not change[key].strip()
                for key in ("field", "recommendation", "expected_effect")
            ):
                raise ValueError("review suggested change must include field, recommendation and expected_effect")
    for key in ("keep_unchanged", "limitations"):
        if not isinstance(report.get(key), list) or any(not isinstance(x, str) for x in report[key]):
            raise ValueError(f"review.{key} must be a list of strings")
    if not report["needs_revision"] and any(issue["priority"] in ("P0", "P1") for issue in issues):
        raise ValueError("review must request revision while P0 or P1 issues remain")


def review_rank(report):
    """A bounded heuristic; prioritize major defects over self-reported scores."""
    priorities = [issue["priority"] for issue in report["issues"]]
    return (priorities.count("P0"), priorities.count("P1"),
            -report["realism_score"], -report["reference_score"])


class SingleSceneAgent:
    def __init__(self, client, asset_catalog, renderer, scene_profile="kitchen_oil_fire"):
        if scene_profile not in SCENE_PROFILES:
            raise ValueError(f"scene_profile must be one of {SCENE_PROFILES}")
        validate_asset_catalog(asset_catalog)
        self.client = client
        from .asset_retrieval import retrieve_assets
        self.asset_catalog, self.asset_search = retrieve_assets(asset_catalog, profile=scene_profile)
        self.renderer = renderer
        self.scene_profile = scene_profile
        self.messages = []

    def _ask(self, request, trace_dir, name):
        self.messages.append(request)
        # Keep a readable audit trail without duplicating base64 image payloads on disk.
        trace = copy.deepcopy(self.messages)
        for message in trace:
            if isinstance(message["content"], list):
                for part in message["content"]:
                    if part.get("type") == "image_url":
                        part["image_url"]["url"] = "[image data omitted; see saved reference / round render]"
        write_json(trace_dir / f"{name}_request.json", trace)
        result = self.client.complete_json(self.messages, max_tokens=8192)
        self.messages.append({"role": "assistant", "content": json.dumps(result, ensure_ascii=False)})
        write_json(trace_dir / f"{name}_response.json", result)
        return result

    def _generate(self, observation, round_dir, attempts, report=None, spec=None):
        from .asset_retrieval import retrieve_assets
        self.asset_catalog, self.asset_search = retrieve_assets(self.asset_catalog,
            queries=[obj.get("category", "") for obj in observation["objects"]], profile=self.scene_profile,
            synbody_subject=getattr(self, '_synbody_subject', None))
        request = generation_request(observation, self.asset_catalog, report, spec)
        for attempt in range(1, attempts + 1):
            candidate = self._ask(request, round_dir, f"scene_attempt_{attempt}")
            try:
                if not isinstance(candidate, dict) or candidate.get("schema_version") != "1.1":
                    raise ValueError("scene must be an object with schema_version 1.1")
                if candidate.get("scene_id") != observation["scene_id"]:
                    raise ValueError("scene_id must match the reference observation")
                if not isinstance(candidate.get("robot"), dict):
                    raise ValueError("scene must include the required FrankaPanda robot")
                if self.scene_profile != "generic":
                    candidate["scene_profile"] = self.scene_profile
                normalize_scenario_additions(candidate, observation, self.scene_profile)
                if candidate.get('custom_assets'):
                    self.asset_catalog, custom_search = retrieve_assets(self.asset_catalog,
                        queries=[a.get('category', '') for a in candidate['custom_assets']
                                 if isinstance(a, dict)], profile=self.scene_profile,
                        synbody_subject=getattr(self, '_synbody_subject', None))
                    self.asset_search.setdefault('custom_asset_searches', []).append(custom_search)
                from .cookware_selection import bind_cookware
                bind_cookware(candidate, self.asset_catalog)
                effective, catalog = effective_asset_catalog(self.asset_catalog, candidate)
                validate_scene_spec(candidate, catalog, observation=observation, profile=self.scene_profile)
                resolved = compile_scene(candidate, self.asset_catalog, repair_scenario_geometry=True,
                                         repair_layout_geometry=self.scene_profile in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"})
                from .framing import configure_scene_framing
                configure_scene_framing(resolved, effective, self.scene_profile, observation,
                                        candidate.get('framing_priority', []))
                for adjustment in resolved["geometry_adjustments"]:
                    object_id = adjustment["object_id"]
                    position = next(obj["position_m"] for obj in resolved["objects"] if obj["id"] == object_id)
                    next(obj for obj in candidate["objects"] if obj["id"] == object_id)["position_m"] = position
                    candidate.setdefault("assumptions", []).append(f"Geometry repair moved {object_id} to {position}.")
                write_json(round_dir / "scene_spec.json", candidate)
                write_json(round_dir / "resolved_scene.json", resolved)
                write_json(round_dir / "scene_config.json", resolved["omnigibson_config"])
                write_json(round_dir / "effective_asset_catalog.json", effective)
                write_json(round_dir / "validation.json", {
                    "schema_version": "1.1", "scene_id": observation["scene_id"],
                    "static_validation": "passed", "runtime_validation": "not_run",
                })
                return candidate, resolved
            except (ValueError, KeyError, TypeError, IndexError) as error:
                write_json(round_dir / f"scene_attempt_{attempt}_error.json", {"error": str(error)})
                if attempt == attempts:
                    raise ValueError(f"scene validation failed after {attempts} attempts: {error}") from error
                request = text_message(
                    f"Tool result: scene validation failed: {error}. Repair the candidate in this "
                    "session and return a complete scene_spec.json. Preserve observed identities."
                )

    def _review(self, spec, resolved, round_dir, previous, attempts):
        if previous:
            self.messages.append(image_message("PREVIOUS ACCEPTED SIMULATION RENDER",
                                               image_data_url(previous["directory"] / "render" / "scene.png")))
        self.messages.append(image_message("CURRENT SIMULATION RENDER: runtime validation passed",
                                           image_data_url(round_dir / "render" / "scene.png")))
        request = review_request(spec, resolved, previous["report"] if previous else None)
        for attempt in range(1, attempts + 1):
            report = self._ask(request, round_dir, f"review_attempt_{attempt}")
            try:
                validate_review(report, {obj["id"] for obj in spec["objects"]})
                write_json(round_dir / "visual_review.json", report)
                return report
            except ValueError as error:
                if attempt == attempts:
                    raise
                request = text_message(f"Review JSON validation failed: {error}. Return corrected review JSON.")

    def _publish(self, output_dir, session_dir, observation, best, manifest):
        directory = best["directory"]
        for name in ("scene_spec.json", "resolved_scene.json", "scene_config.json", "validation.json", "visual_review.json"):
            if (directory / name).exists():
                shutil.copy2(directory / name, output_dir / name)
        write_json(output_dir / "scene_observation.json", observation)
        if (output_dir / "render").exists():
            shutil.move(str(output_dir / "render"), str(session_dir / "previous_published_render"))
        shutil.copytree(directory / "render", output_dir / "render")
        runtime_path = output_dir / "render" / "runtime_validation.json"
        runtime = load_json(runtime_path)
        runtime["render"] = str(output_dir / "render" / "scene.png")
        if (output_dir / "render" / "scene_state.json").exists():
            runtime["scene_state"] = str(output_dir / "render" / "scene_state.json")
        write_json(runtime_path, runtime)
        validation = load_json(output_dir / "validation.json")
        validation["runtime_validation"] = "passed"
        validation["visual_review"] = "needs_revision" if best["report"]["needs_revision"] else "accepted"
        write_json(output_dir / "validation.json", validation)
        write_observation_review(output_dir, observation, self.asset_catalog)
        shutil.copy2(session_dir / manifest["reference_image"], output_dir / "review" / manifest["reference_image"])
        shutil.copy2(directory / "effective_asset_catalog.json", output_dir / "review" / "effective_asset_catalog.json")
        write_json(output_dir / "review" / "custom_assets.json", {
            "schema_version": "1.1", "assets": load_json(directory / "scene_spec.json").get("custom_assets", []),
        })
        write_json(output_dir / "review" / "run_manifest.json", manifest)
        write_json(output_dir / "input_manifest.json", {
            "schema_version": "1.1", "scene_id": observation["scene_id"],
            "image_path": manifest["image_path"], "image_sha256": manifest["image_sha256"],
            "agent_model": manifest["agent_model"], "scene_profile": self.scene_profile,
            "prompt_version": PROMPT_VERSION, "session_directory": str(session_dir),
        })

    def run(self, image_path, output_dir, scene_id=None, max_revisions=2, attempts=3):
        if type(max_revisions) is not int or not 0 <= max_revisions <= 5:
            raise ValueError("max_revisions must be between 0 and 5")
        if type(attempts) is not int or not 1 <= attempts <= 10:
            raise ValueError("attempts must be between 1 and 10")
        image_path = Path(image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        output_dir = Path(output_dir).resolve()
        copy_reference_image(image_path, output_dir)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        session_dir = output_dir / "agent_runs" / f"{stamp}_{uuid4().hex[:8]}"
        session_dir.mkdir(parents=True)
        from .synbody import scene_catalog
        self.asset_catalog, self.asset_search, self._synbody_subject = scene_catalog(
            self.asset_catalog, session_dir, self.scene_profile)
        reference_name = f"reference{image_path.suffix.lower()}"
        reference = session_dir / reference_name
        shutil.copy2(image_path, reference)
        scene_id = scene_id or re.sub(r"[^A-Za-z0-9_]", "_", image_path.stem)
        if not scene_id or not scene_id[0].isalpha():
            scene_id = f"scene_{scene_id}"
        manifest = {
            "schema_version": "1.1", "mode": "single_agent", "status": "running",
            "scene_id": scene_id, "image_path": str(image_path),
            "image_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
            "reference_image": reference_name, "prompt_version": PROMPT_VERSION,
            "agent_model": getattr(self.client, "model", "test_double_or_unknown"),
            "scene_profile": self.scene_profile, "max_revisions": max_revisions,
            "rounds": [], "session_directory": str(session_dir),
        }
        manifest_path = session_dir / "agent_manifest.json"
        write_json(manifest_path, manifest)
        self.messages = [{"role": "system", "content": system_prompt(self.asset_catalog, self.scene_profile)}]
        self.messages.append(image_message("ORIGINAL REFERENCE IMAGE", image_data_url(reference)))
        best = None
        try:
            print("[agent] Analyzing reference image...", flush=True)
            request = text_message(f"Stage: OBSERVATION. scene_id={scene_id}. Return the observation JSON. "
                                   "Describe only visible evidence; leave hidden room completion for planning.")
            for attempt in range(1, attempts + 1):
                observation = self._ask(request, session_dir, f"observation_attempt_{attempt}")
                try:
                    validate_observation(observation, profile=self.scene_profile)
                    if observation["scene_id"] != scene_id:
                        raise ValueError(f"observation scene_id must be {scene_id}")
                    break
                except (ValueError, KeyError, TypeError) as error:
                    if attempt == attempts:
                        raise
                    request = text_message(f"Observation validation failed: {error}. Return corrected observation JSON.")
            write_json(session_dir / "scene_observation.json", observation)
            write_json(session_dir / "base_asset_catalog.json", self.asset_catalog)
            for index in range(max_revisions + 1):
                directory = session_dir / f"round_{index:02d}"
                directory.mkdir()
                print(f"[agent] Round {index}: {'revising' if best else 'generating'} scene JSON...", flush=True)
                record = {"round": index, "directory": str(directory), "status": "generating"}
                manifest["rounds"].append(record)
                write_json(manifest_path, manifest)
                try:
                    spec, resolved = self._generate(observation, directory, attempts,
                                                   best["report"] if best else None,
                                                   best["spec"] if best else None)
                    print(f"[agent] Round {index}: rendering (see {directory / 'render' / 'runtime.log'})...", flush=True)
                    record["status"] = "rendering"
                    write_json(manifest_path, manifest)
                    self.renderer(directory / "resolved_scene.json", directory / "render")
                    runtime = load_json(directory / "render" / "runtime_validation.json")
                    if runtime.get("runtime_validation") != "passed" or not (directory / "render" / "scene.png").is_file():
                        raise RuntimeError("No verified current render; refusing visual review of missing/stale images")
                    print(f"[agent] Round {index}: comparing render with reference...", flush=True)
                    report = self._review(spec, resolved, directory, best, attempts)
                    candidate = {"directory": directory, "report": report, "spec": spec, "round": index}
                    improved = best is None or review_rank(report) < review_rank(best["report"])
                    record.update(status="accepted" if improved else "rejected_no_improvement",
                                  realism_score=report["realism_score"], reference_score=report["reference_score"])
                    if improved:
                        best = candidate
                    else:
                        manifest["stop_reason"] = "no_improvement"
                        break
                    if not report["needs_revision"]:
                        manifest["stop_reason"] = "review_accepted"
                        break
                except Exception as error:
                    record.update(status="failed", error=str(error))
                    write_json(manifest_path, manifest)
                    if best is None:
                        raise
                    manifest["stop_reason"] = "revision_failed_kept_previous"
                    break
                finally:
                    write_json(manifest_path, manifest)
            manifest.setdefault("stop_reason", "revision_limit_reached")
            manifest.update(status="completed", selected_round=best["round"],
                            needs_revision=best["report"]["needs_revision"],
                            score_note="Model visual estimates; geometry/runtime checks do not certify visual realism.")
            self._publish(output_dir, session_dir, observation, best, manifest)
            write_json(manifest_path, manifest)
            write_json(output_dir / "agent_manifest.json", manifest)
            print(f"[agent] Selected round {best['round']}; stop reason: {manifest['stop_reason']}", flush=True)
            return output_dir / "resolved_scene.json"
        except Exception as error:
            manifest.update(status="failed", error=str(error))
            write_json(manifest_path, manifest)
            raise
