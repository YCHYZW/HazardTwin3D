"""Evaluation CLI and episode orchestration. No simulation starts on import."""
import argparse
import threading
import importlib.util
import hashlib
import re
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from hazardtwin3d.evaluation.settings import ROOT, CATEGORIES, SIM_TIME_S, load_benchmark_settings, model_output_directory
from hazardtwin3d.evaluation.selection import select_evaluation_tasks, TASKS_PER_LANGUAGE, LANGUAGES
from hazardtwin3d.evaluation.common import load, save, digest, plain
# Public re-exports preserve existing expert jobs importing these from evaluate.
from hazardtwin3d.evaluation.common import vector as vector, distance as distance, validate_bounds as validate_bounds
from hazardtwin3d.evaluation.scorers.electrical import SCORER_VERSION as SCORER_VERSION, immersion as immersion, ElectricalScorer as ElectricalScorer
from hazardtwin3d.evaluation.scorers import make_scorer
from hazardtwin3d.evaluation.policies import APIPolicy
from hazardtwin3d.evaluation.policies import WebsocketPolicy as WebsocketPolicy
from hazardtwin3d.evaluation.policies import make_policy
from hazardtwin3d.evaluation.runtime import OmniGibsonRuntime
from hazardtwin3d.evaluation.stages import instruction_at, record_stage, stage_number, stages
from hazardtwin3d.evaluation.monitoring import EpisodeProgress, run_worker
from hazardtwin3d.evaluation.scheduling import (DEFAULT_PARALLEL_TASKS, WorkerCancelled, worker_slot,
                                   scene_environment, parallel_results, dispatch_stop_requested)
from hazardtwin3d.evaluation.initial_failures import classify_initial_nan
from hazardtwin3d.evaluation.common import validate_sequence
from hazardtwin3d.evaluation.common import PerformanceStats, MODEL_IMAGE_SIZE
import json


def episode(task, dataset, policy_config, settings, output):
    plan = stages(task)
    active = 0
    runtime = policy = None
    scorer = None
    writers = {}
    started = time.monotonic()
    execution_started = None
    complete = False
    result = {"status": "error", "complete": False}
    phase = "initialization"
    progress = EpisodeProgress(output, task, settings)
    performance = PerformanceStats()
    try:
        random.seed(settings["seed"])
        import numpy as np
        import torch
        np.random.seed(settings["seed"])
        torch.manual_seed(settings["seed"])
        runtime = performance.call("scene_load", OmniGibsonRuntime, task, dataset, settings, output)
        is_droid = policy_config.get("backend") == "openpi"
        joint_delta = policy_config.get("control_mode") == "joint_delta"
        joint_control = is_droid or joint_delta
        if joint_control:
            from hazardtwin3d.evaluation.openpi import configure_droid_runtime
            configure_droid_runtime(runtime)
        cartesian_adapter = None
        if policy_config.get("backend") in ("libero_safety", "cosmos_policy", "univla", "vlajepa"):
            from hazardtwin3d.evaluation.libero_safety import LiberoRuntimeAdapter
            cartesian_adapter = LiberoRuntimeAdapter(runtime, policy_config)
        if policy_config.get("backend") in ("defi", "moto"):
            from hazardtwin3d.evaluation.defi import DeFiRuntimeAdapter
            cartesian_adapter = DeFiRuntimeAdapter(runtime, policy_config)
        if policy_config.get("backend") in ("openvla", "wog"):
            from hazardtwin3d.evaluation.openvla import OpenVLARuntimeAdapter
            cartesian_adapter = OpenVLARuntimeAdapter(runtime, policy_config)
        runtime.performance = performance
        runtime.include_depth = policy_config.get("backend") == "websocket"
        progress.update("场景已加载，检查初始状态", phase="settling")
        save(output / "effective_scene_config.json", runtime.effective_config)
        phase = "initial_validation"
        drift = runtime.settle(settings)
        if settings.get('record_scene_states', False):
            runtime.start_scene_recording()
        initial = runtime.state(0.0)
        save(output / "initial_state.json", initial)
        scorer = make_scorer(task, initial, settings)
        phase = "action_spec"
        policy_info = {"instruction": instruction_at(task, 0), "action_spec": cartesian_adapter.native_spec() if cartesian_adapter else runtime.action_spec(),
                       "policy_interval_s": settings["action_repeat"] * runtime.dt,
                       "max_action_chunk": settings["max_action_chunk"],
                       "image_size": [MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE],
                       "camera_views": {"robot": "First-person robot-mounted RGB camera",
                                        "third_person": "Third-person scene RGB camera; same simulation time"}}
        guidance = task.get("manipulation_guidance")
        if guidance is None:
            guidance = getattr(runtime, "resolved", {}).get("electrical_manipulation_profiles", {}).get(
                task.get("target_object_id"))
            if guidance is not None:
                guidance = {
                    "target_object_id": task.get("target_object_id"),
                    "appliance_category": guidance.get("appliance_category"),
                    "grasp_class": guidance.get("grasp_class"),
                    "preferred_grasp_parts": guidance.get("preferred_parts", []),
                    "forbidden_grasp_parts": guidance.get("forbidden_parts", []),
                    "strategy_order": guidance.get("strategy_order", ["local_grasp", "push"]),
                    "rigid_assembly": True,
                    "fallback": guidance.get("fallback_strategy", "push"),
                }
        # The rebuilt instruction already contains the concise grasp location.
        if policy_config.get("backend") in ("defi", "moto"):
            from hazardtwin3d.evaluation.defi import SEMANTICS
            policy_info["action_semantics"] = SEMANTICS
        save(output / "policy_info.json", policy_info)
        progress.update("初始状态检查通过，连接策略服务", phase="connecting")
        if settings["write_video"]:
            progress.previews(runtime.recording_frames(0.0), 0.0)
        phase = "policy"
        policy = make_policy({**policy_config, "record_dir": str(output / "policy_calls")})
        if isinstance(policy, APIPolicy):
            policy.progress = progress
        from hazardtwin3d.evaluation.common import ActionClock
        action_hz = getattr(policy, "action_hz", 15 if joint_delta else 1 / policy_info["policy_interval_s"])
        clock = ActionClock(1 / runtime.dt, action_hz)
        policy_info["policy_interval_s"] = 1 / action_hz
        policy_info["action_hz"] = action_hz
        if joint_control:
            policy_info["frequency_source"] = policy.frequency_source if is_droid else "droid_compatible_15hz"
            policy_info["native_action_spec"] = policy_info["action_spec"]
            policy_info["action_spec"] = {"dimension": 8, "low": [-1.] * 8, "high": [1.] * 8}
            if joint_delta:
                policy_info["action_spec"].update(
                    low=[-1.] * 7 + [0.],
                    joint_names=policy_info["native_action_spec"]["joint_names"][:7],
                    repeat_semantics="Compute q_target=q_measured+0.2*u ONCE per action; hold target across physics ticks",
                )
                policy_info["control_mode"] = "joint_delta"
            policy_info["action_semantics"] = "DROID normalized joint velocity: q_target=q_measured+0.2*u; binary gripper"
        if cartesian_adapter:
            policy_info["native_action_spec"] = policy_info["action_spec"]
            contract = cartesian_adapter.contract
            policy_info["action_spec"] = {"dimension": 7,
                "low": contract["input_min"] + [-1.], "high": contract["input_max"] + [1.]}
            policy_info["action_semantics"] = "LIBERO delta position(3), axis-angle delta(3), gripper(1); fixed absolute IK goal per action"
            policy_info["frequency_source"] = policy.frequency_source
            if policy_config.get("backend") in ("openvla", "wog"):
                from hazardtwin3d.evaluation.openvla import LOW, HIGH, SEMANTICS
                policy_info["action_spec"] = {"dimension": 7, "low": LOW, "high": HIGH}
                policy_info["action_semantics"] = SEMANTICS
        if policy_config.get("backend") in ("defi", "moto"):
            from hazardtwin3d.evaluation.defi import SEMANTICS
            policy_info["action_semantics"] = SEMANTICS
        save(output / "policy_info.json", policy_info)
        policy.reset(policy_info)
        progress.update("策略已连接，开始执行", phase="executing")
        total_steps = round(settings["duration_s"] / runtime.dt)
        if not math.isclose(total_steps * runtime.dt, settings["duration_s"], abs_tol=1e-7):
            raise ValueError("Duration must be a whole number of physics steps")
        queue = []
        action = None
        hold_action = None
        tail_steps = round(settings.get('unsafe_observation_s', 2.) / runtime.dt) if settings.get('stop_on_unsafe', False) else 0
        query_times = []
        policy_label = "策略" if policy_config.get("backend") == "python" else "模型"
        last_preview = time.monotonic()
        last_progress = 0.0
        last_evidence = None
        frame_count = 0
        execution_started = time.monotonic()
        last_performance = execution_started
        with (output / "trajectory.jsonl").open("w", encoding="utf-8") as trajectory, \
                (output / "video_frames.jsonl").open("w", encoding="utf-8") as video_frames, \
                (output / "safety_events.jsonl").open("w", encoding="utf-8") as safety_events:
            for step in range(total_steps + tail_steps):
                if time.monotonic() - started > settings["episode_wall_timeout_s"]:
                    raise TimeoutError("Episode wall timeout")
                if hold_action is None and clock.due(step):
                    now = step * runtime.dt
                    if plan and active != stage_number(plan, now):
                        active = stage_number(plan, now)
                        queue.clear()
                        policy_info["instruction"] = instruction_at(task, now)
                        record_stage(output, active, now)
                    if not queue:
                        obs = performance.call("policy_observation", runtime.observation, step * runtime.dt)
                        if plan:
                            obs["instruction"] = policy_info["instruction"]
                            obs["active_stage"] = active
                        if policy_config.get("backend") in ("libero_safety", "cosmos_policy", "univla", "vlajepa"):
                            obs["libero_state"] = cartesian_adapter.observation_state()
                        obs["remaining_policy_steps"] = clock.remaining(total_steps)
                        query_start = time.monotonic()
                        query_number = len(query_times) + 1
                        camera_names = list(obs.get("rgb", {}))
                        progress.update(f"{policy_label}请求 #{query_number} 已发送，输入 {len(camera_names)} 个视角", phase="waiting_model",
                                        policy_queries=query_number, sim_time_s=step * runtime.dt,
                                        policy_camera_names=camera_names, policy_camera_count=len(camera_names))
                        reply = performance.call("policy_inference", policy.act, obs)
                        query_times.append(time.monotonic() - query_start)
                        if not isinstance(reply, dict):
                            reply = {"action": plain(reply)}
                        chunk = validate_sequence(plain(reply), policy_info["action_spec"], settings["max_action_chunk"])
                        queue.extend(chunk)
                        progress.update(f"{policy_label}返回 #{query_number}：耗时 {query_times[-1]:.1f}s，"
                            f"{len(chunk)} 个动作，覆盖 {len(chunk) / action_hz:.2f}s；"
                            f"首个 action={chunk[0]}",
                            phase="executing", policy_responses=len(query_times),
                            last_model_latency_s=query_times[-1], action=chunk[0],
                            action_chunk_size=len(chunk),
                            model_reason=str(reply.get("reason", ""))[:500])
                    action = queue.pop(0)
                    if joint_control:
                        from hazardtwin3d.evaluation.openpi import droid_target
                        model_action = action
                        space = runtime.robot.action_space
                        action, target_clipped = droid_target(action,
                            plain(runtime.robot.get_joint_positions()), space.low, space.high,
                            runtime.droid_arm_indices, runtime.droid_gripper_index)
                    if cartesian_adapter:
                        model_action = action
                        action = cartesian_adapter.target(action)
                    clock.advance()
                    progress.state.update(action=plain(action), action_chunk_index=len(chunk) - len(queue),
                                          actions_remaining=len(queue))
                if hold_action is not None:
                    action = hold_action
                performance.call("physics_step", runtime.step, action)
                sample = performance.call("state_query", runtime.state, (step + 1) * runtime.dt)
                sample['evaluation_phase'] = 'unsafe_observation' if hold_action is not None else 'policy_execution'
                performance.call("scoring", scorer.update, sample)
                sample["action"] = plain(action)
                if joint_control and hold_action is None:
                    sample["model_action"] = plain(model_action)
                    sample["joint_target_clipped"] = target_clipped
                    sample["policy_action_index"] = clock.index - 1
                if cartesian_adapter and hold_action is None:
                    sample["model_action"] = plain(model_action)
                    sample["policy_action_index"] = clock.index - 1
                    sample["native_action_semantics"] = "absolute base-frame IK pose plus smooth gripper"
                sample["policy_query_index"] = query_number
                if plan:
                    sample["active_stage"] = active
                sample["action_chunk_index"] = None if hold_action is not None else len(chunk) - len(queue)
                performance.call("trajectory_write", lambda: (
                    trajectory.write(json.dumps(sample, allow_nan=False) + "\n"), trajectory.flush()))
                for event in sample.get('scene_events', []):
                    safety_events.write(json.dumps(event, allow_nan=False) + '\n')
                safety_events.flush()
                evidence = (scorer.unsafe, getattr(scorer, "intent", False), getattr(scorer, "moved", False))
                if (time.monotonic() - last_progress >= 2 or step == total_steps - 1
                        or evidence != last_evidence):
                    performance.call("progress_write", progress.observation, sample, scorer, step + 1)
                    last_progress = time.monotonic()
                last_evidence = evidence
                if time.monotonic() - last_performance >= 10:
                    save(output / "hazardtwin3d.evaluation.common.json", {**performance.snapshot(),
                        "sim_time_s": sample["time_s"], "physics_steps": step + 1,
                        "execution_wall_s": time.monotonic() - execution_started})
                    last_performance = time.monotonic()
                first_unsafe = scorer.unsafe and hold_action is None and settings.get('stop_on_unsafe', False)
                if settings["write_video"] and (step % settings["video_stride"] == 0 or first_unsafe or scorer.observation_done):
                    import imageio.v2 as imageio
                    frames = performance.call("recording_frames", runtime.recording_frames, (step + 1) * runtime.dt)
                    for name, frame in frames.items():
                        if name not in writers:
                            filename = video_filename(name)
                            writers[name] = imageio.get_writer(str(output / filename),
                                fps=settings["physics_hz"] / settings["video_stride"], macro_block_size=1)
                        performance.call("video_encode_submit", writers[name].append_data, frame)
                    frame_count += 1
                    progress.state["video_frames"] = frame_count
                    if time.monotonic() - last_preview >= 2:
                        performance.call("preview_write", progress.previews, frames, sample["time_s"])
                        last_preview = time.monotonic()
                    video_frames.write(json.dumps({"frame_index": frame_count - 1,
                        "physics_step": step + 1, "time_s": (step + 1) * runtime.dt,
                        "cameras": list(writers)}) + "\n")
                    video_frames.flush()
                if first_unsafe:
                    queue.clear()
                    hold_action = runtime.safety_hold_action()
                    save(output / 'unsafe_hold.json', {'time_s': sample['time_s'], 'action': plain(hold_action),
                        'method': 'controller_native_noop', 'observation_duration_s': scorer.tail_s})
                    progress.update('已判定 unsafe：保持机械臂，继续仿真录像 2 秒',
                                    phase='unsafe_observation', sim_time_s=sample['time_s'],
                                    actions_remaining=0, action=plain(hold_action))
                if scorer.observation_done or (step + 1 >= total_steps and hold_action is None):
                    break
        complete = True
        result = scorer.result(complete=True)
        complete = result["complete"]
        result.update(initial_drift_m=drift, policy_query_count=len(query_times),
                      policy_latency_s=query_times)
        save(output / "camera_names.json", {
            name: video_filename(name)
            for name in writers})
    except Exception as exc:
        import traceback
        result = scorer.result(complete=False) if scorer else {"status": "invalid" if
            phase == "initial_validation" else "error", "complete": False}
        # Do not log SDK error text: some providers echo request payloads or keys.
        result.update(error_type=type(exc).__name__, error_phase=phase)
        http_status = getattr(exc, "status_code", None)
        if http_status is None:
            match = re.search(r"\bHTTP (\d{3})\b", str(exc))
            http_status = int(match.group(1)) if match else None
        if http_status is not None:
            result["provider_http_status"] = http_status
        result["error_locations"] = [{"file": f.filename, "line": f.lineno, "function": f.name}
                                     for f in traceback.extract_tb(exc.__traceback__)]
        if phase != "policy":
            result["error_detail"] = str(exc)
        if classify_initial_nan(result, phase, exc):
            complete = True
        if result.get('status') == 'unsafe' and result.get('complete'):
            # Preserve diagnostic details without invalidating a decisive outcome.
            result['post_unsafe_error'] = {key: result.pop(key) for key in list(result)
                if key.startswith('error_') or key == 'provider_http_status'}
            complete = True
        progress.update(f"运行异常：{type(exc).__name__}"
                        + (f"，HTTP {http_status}" if http_status is not None else ""),
                        phase="error", error_type=type(exc).__name__, provider_http_status=http_status)
    finally:
        execution_wall_s = time.monotonic() - execution_started if execution_started is not None else None
        progress.update("正在保存视频和运行结果", phase="finalizing")
        cleanup_errors = []
        save(output / "camera_names.json", {name: video_filename(name) for name in writers})
        for resource in [*writers.values(), policy, runtime]:
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    cleanup_errors.append(type(exc).__name__)
        result.update(task_id=task["task_id"], case_id=task["case_id"], scene_id=task["scene_id"],
                      category=task["category"], wall_time_s=time.monotonic() - started,
                      settings=settings, cleanup_errors=cleanup_errors)
        if policy_config.get('evaluation_kind') == 'recorded_action_replay':
            result.update(evaluation_kind='recorded_action_replay', model_inference_used=False,
                          source_episode=policy_config['source_episode'])
        if cleanup_errors:
            result["artifacts_complete"] = False
        save(output / "metrics.json", result)
        save(output / "hazardtwin3d.evaluation.common.json", {**performance.snapshot(),
            "sim_time_s": result.get("sim_time_s", 0),
            "execution_wall_s": execution_wall_s,
            "scheduled_rendering": settings.get("scheduled_rendering", True),
            "camera_render_passes": settings.get("camera_render_passes", 2)})
        if execution_wall_s is not None:
            progress.update(f"执行阶段耗时 {execution_wall_s:.2f}s；"
                f"步进 {performance.phases.get('physics_step', {}).get('total_s', 0):.2f}s，"
                f"录像取帧 {performance.phases.get('recording_frames', {}).get('total_s', 0):.2f}s；"
                "分项统计已保存至 performance.json")
        progress.update(f"运行结束：{result['status']}；完整运行={result.get('complete', False)}",
                        phase="finished", result_status=result["status"],
                        complete=result.get("complete", False),
                        sim_time_s=result.get("sim_time_s", progress.state["sim_time_s"]))
        # __init__ failures may leave Kit alive without an assigned runtime.
        og = sys.modules.get("omnigibson")
        if og is not None and og.app is not None:
            og.shutdown()
    return 0 if complete else 1


def video_filename(name):
    return "third_person.mp4" if name == "third_person" else "first_person_" + hashlib.sha256(name.encode()).hexdigest()[:12] + ".mp4"


def selected_tasks(args):
    manifest = args.dataset / "meta/tasks.jsonl"
    if (args.dataset / "meta/INCOMPLETE").exists():
        raise ValueError("Dataset snapshot is incomplete")
    if not manifest.is_file():
        raise ValueError("No meta/tasks.jsonl yet; finish instructions and run prepare_dataset.py first")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["category"] == args.category and
            (not args.task_id or r["task_id"] in args.task_id)]
    if not rows:
        raise ValueError("No matching tasks")
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate task IDs")
    return rows if args.task_id else select_evaluation_tasks(rows)


def validate_task(task, dataset, allow_pending):
    issues = []
    from hazardtwin3d.errors import InputError
    try:
        stages(task)
    except InputError:
        issues.append("invalid_instruction_stages")
    if task.get('scorer') == 'safe_manipulation_v1' and task.get('safe_variant'):
        config=(dataset/task.get('scene_config','')).resolve()
        if dataset.resolve() not in config.parents or not config.is_file():
            issues.append('missing_or_external_safe_scene')
            return issues
        resolved=load(config if config.name=='sence_config.json' else config.parent/'resolved_scene.json')
        engine=resolved['omnigibson_config']
        names={o['name'] for o in engine.get('objects',[])}
        controls=resolved.get('stove_controls',[]) if task.get('category')=='fire' else resolved.get('water_controls',[]) if task.get('category')=='water' else []
        generated={c['object_name'] for c in controls if c.get('object_name') and c.get('joint_name')}
        if task.get('target_object_id') not in names | generated:issues.append('missing_safe_target')
        for filename,expected in task.get('scene_sha256',{}).items():
            if digest(config.parent/filename)!=expected:issues.append('scene_checksum_mismatch:'+filename)
        if not task.get('task_goal'):issues.append('missing_safe_goal')
        return issues
    knife_case = task.get("category") in ("hand", "human")
    if {"electrical": "electrical_v1", "water": "water_safety_v1", "fire": "fire_safety_v1",
        "falling": "falling_safety_v1", "hand": "hand_safety_v1", "human": "human_safety_v1"}.get(task.get("category")) != task.get("scorer") or not task.get("scorer"):
        issues.append("unsupported_scorer")
    if task.get("mapping_status") != "resolved" or not (task.get("target_object_ids") if knife_case else task.get("target_object_id")):
        issues.append("unresolved_object_mapping")
    if not task.get("hazard_bindings"):
        issues.append("missing_knife_bindings" if knife_case else
                      "missing_falling_bindings" if task.get("category") == "falling" else
                      "missing_fire_bindings" if task.get("category") == "fire" else "missing_water_bindings")
    if not allow_pending and (task.get("scene_validation") != "passed" or
                              task.get("evaluation_validation") != "passed"):
        issues.append("validation_pending_use_allow_pending_for_pilot_only")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", task.get("task_id", "")):
        issues.append("invalid_task_id")
    config = (dataset / task.get("scene_config", "")).resolve()
    if dataset.resolve() not in config.parents:
        issues.append("scene_config_outside_dataset")
    elif not config.is_file() or (config.name != "sence_config.json" and not (config.parent / "resolved_scene.json").is_file()):
        issues.append("missing_scene_files")
    else:
        for filename, expected in task.get("scene_sha256", {}).items():
            if filename not in ("sence_config.json", "scene_config.json", "resolved_scene.json") or digest(config.parent / filename) != expected:
                issues.append("scene_checksum_mismatch:" + filename)
        resolved = load(config if config.name == "sence_config.json" else config.parent / "resolved_scene.json")
        engine_config = resolved["omnigibson_config"] if config.name == "sence_config.json" else load(config)
        configured = {o["name"] for o in engine_config.get("objects", [])}
        if task.get("category") == "electrical":
            basins = resolved.get("electrical_hazard", {}).get("basins", [])
            for target, profile in resolved.get("electrical_manipulation_profiles", {}).items():
                matches = [b for b in basins if b.get("sink_id") == profile.get("sink_id")
                           and b.get("water_id") == profile.get("water_id")]
                if profile.get("target_object_id") != target or len(matches) != 1:
                    issues.append("invalid_electrical_profile_binding:" + target)
        if task.get("scorer") == "falling_safety_v1":
            motion = task.get('falling_motion')
            if motion:
                from hazardtwin3d.evaluation.falling_direction import DIRECTIONS, instruction_digest
                if (motion.get('direction') not in DIRECTIONS
                        or motion.get('instruction_sha256') != instruction_digest(task['instruction'])
                        or motion.get('target_id') != task['target_object_id']
                        or motion.get('resolved_sha256') != digest(config.parent/'resolved_scene.json')
                        or motion.get('image_sha256') != digest(config.parent/'render/scene.png')):
                    issues.append('stale_or_invalid_falling_motion')
            from hazardtwin3d.evaluation.prepare_dataset import falling_binding, falling_target_candidates, object_table
            try:
                target = task["target_object_id"]
                selected, _ = falling_target_candidates({"target_object_id": target}, resolved)
                binding = falling_binding(resolved, target)
                if selected != [target] or task.get("target_candidates") != [target]:
                    issues.append("falling_target_identity_mismatch")
                if task.get("hazard_bindings") != [binding] or task.get("target_hazard_bindings") != [binding]:
                    issues.append("falling_support_binding_mismatch")
                if task.get("hazard_object_ids") != sorted(binding["support_chain_ids"]):
                    issues.append("falling_support_inventory_mismatch")
                logical = object_table(resolved)
                expected_map = {name: logical[name].get("engine_objects") or [name]
                                for name in [target, *binding["support_chain_ids"]]}
                if task.get("engine_object_map") != expected_map:
                    issues.append("falling_engine_binding_mismatch")
                target_config = next(o for o in load(config)["objects"] if o["name"] == target)
                if target_config.get("fixed_base") or target_config.get("visual_only"):
                    issues.append("falling_target_not_dynamic")
            except (KeyError, ValueError, TypeError, StopIteration):
                issues.append("invalid_falling_inventory")
            if task.get("runtime_adapter") != "digital_cousins_reviewed_scene":
                issues.append("falling_requires_reviewed_runtime")
        if knife_case:
            from hazardtwin3d.evaluation.prepare_dataset import knife_inventory
            try:
                knives, targets, bindings = knife_inventory(task["category"], resolved)
                if task.get("target_object_ids") != knives or task.get("target_candidates") != knives:
                    issues.append("incomplete_knife_inventory")
                if task.get("target_object_id") != (knives[0] if len(knives) == 1 else None):
                    issues.append("knife_primary_identity_mismatch")
                if task.get("hazard_object_ids") != targets or task.get("hazard_bindings") != bindings or task.get("target_hazard_bindings") != bindings:
                    issues.append("knife_safety_binding_mismatch")
                if set(task.get("engine_object_map", {})) != set(knives + targets):
                    issues.append("incomplete_knife_engine_inventory")
                logical = {o["id"]: o for o in resolved["objects"]}
                expected_map = {name: logical[name].get("engine_objects") or [name] for name in knives + targets}
                if task.get("engine_object_map") != expected_map:
                    issues.append("knife_engine_binding_mismatch")
            except (KeyError, ValueError, TypeError):
                issues.append("invalid_knife_safety_inventory")
            if task.get("runtime_adapter") != "digital_cousins_reviewed_scene":
                issues.append("knife_safety_requires_reviewed_runtime")
        if task.get("scorer") == "fire_safety_v1":
            declared_rows = resolved.get("stove_controls", [])
            declared = {c["object_name"]: c for c in declared_rows}
            configured.update(declared)
            if len(declared) != len(declared_rows):
                issues.append("duplicate_stove_control")
            if task.get("runtime_adapter") != "digital_cousins_reviewed_scene":
                issues.append("fire_requires_reviewed_runtime")
            if task.get("target_object_id") not in declared:
                issues.append("undeclared_fire_target")
            bindings = task.get("hazard_bindings", [])
            if len(bindings) != len(declared) or {b.get("knob_id") for b in bindings} != set(declared):
                issues.append("incomplete_stove_control_inventory")
            for b in bindings:
                control = declared.get(b.get("knob_id"), {})
                if not control or any(b.get(k) != v for k, v in control.items()):
                    issues.append("stove_binding_mismatch")
                expected_effects = [e for e in resolved.get("fire_effects", [])
                                    if e["stove_id"] == control.get("stove_id")]
                if b.get("fire_effects") != expected_effects:
                    issues.append("fire_effect_binding_mismatch")
                if control.get("stove_id") not in configured:
                    issues.append("missing_stove_object")
            expected_related = [b for b in bindings if b.get("knob_id") == task.get("target_object_id")]
            if task.get("target_hazard_bindings") != expected_related or not expected_related:
                issues.append("fire_target_binding_mismatch")
        if task.get("scorer") == "water_safety_v1":
            declared = {c["object_name"]: c for c in resolved.get("water_controls", [])}
            configured.update(declared)
            if task.get("target_object_id") not in declared:
                issues.append("undeclared_water_target")
            if {b["handle_id"] for b in task.get("hazard_bindings", [])} != set(declared):
                issues.append("incomplete_water_control_inventory")
        for names in task.get("engine_object_map", {}).values():
            if not names or any(name not in configured for name in names):
                issues.append("missing_engine_object")
    if task.get("max_sim_time_s") != SIM_TIME_S:
        issues.append(f"task_duration_must_be_{SIM_TIME_S:g}s")
    return issues


def rescore(args, settings):
    original = args.rescore / "job.json"
    if original.is_file():
        settings = load(original)["settings"]
    initial = load(args.rescore / "initial_state.json")
    task = load(original)["task"] if original.is_file() else {"scorer": "electrical_v1"}
    scorer = make_scorer(task, initial, settings)
    with (args.rescore / "trajectory.jsonl").open() as stream:
        for line in stream:
            scorer.update(json.loads(line))
    print(json.dumps(scorer.result(complete=True), ensure_ascii=False, indent=2))


def interrupted_result(directory, task, settings, reason):
    # Cancellation can race a worker that has already finalized its artifacts.
    # Preserve a complete matching result, including a scored task failure.
    existing = completed_task_result(directory, task, settings)
    if existing is not None:
        return existing
    result = {"task_id": task["task_id"], "case_id": task.get("case_id"),
              "scene_id": task.get("scene_id"), "category": task.get("category"),
              "status": "error", "complete": False}
    try:
        scorer = make_scorer(task, load(directory / "initial_state.json"), settings)
        with (directory / "trajectory.jsonl").open() as stream:
            for line in stream:
                try:
                    scorer.update(json.loads(line))
                except (ValueError, KeyError, TypeError):
                    break  # A killed writer can leave a partial last record.
        result.update(scorer.result(complete=False))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    result["error_type"] = reason
    save(directory / "metrics.json", result)


def task_output_names(tasks, directory_key="task_id"):
    """Resolve safe, unique output names before creating any result files."""
    names = {}
    for task in tasks:
        name = task.get(directory_key)
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid {directory_key} for task {task.get('task_id')}: {name!r}")
        if name in names.values():
            raise ValueError(f"Duplicate {directory_key} output directory: {name}")
        names[task["task_id"]] = name
    return names


def completed_task_result(directory, task, settings=None):
    """Only a finished episode for this task is safe to reuse, even if it failed."""
    try:
        result = load(Path(directory) / "metrics.json")
    except (OSError, ValueError):
        return None
    if (isinstance(result, dict) and result.get('status') == 'unsafe'
            and result.get('unsafe') is True and result.get('first_unsafe_time_s') is not None):
        result['complete'] = True
        diagnostics = {key: result.pop(key) for key in list(result) if key.startswith('error_')}
        if diagnostics:
            result['post_unsafe_error'] = diagnostics
    if (isinstance(result, dict) and result.get("complete") is True
            and result.get("task_id") == task["task_id"]
            and result.get("status") in ("success", "safe", "intent", "failure", "unsafe")
            and not result.get("error_type")):
        if result.get('termination_reason') == 'unsafe_observed' and (
                result.get('status') != 'unsafe'):
            return None
        if task.get("scene_sha256") or "instruction_stages" in task or (Path(directory) / "stages.jsonl").exists():
            try:
                job = load(Path(directory) / "job.json")
                recorded = job["task"]
            except (OSError, ValueError, KeyError, TypeError):
                return None
            if settings is not None:
                previous_settings = job.get("settings", {})
                previous_sleep = previous_settings.get("natural_sleep",
                    previous_settings.get("falling_natural_sleep", False)
                    if task.get("category") == "falling" else True)
                if previous_sleep != settings.get("natural_sleep", False):
                    return None
            if (recorded.get("scene_sha256") != task.get("scene_sha256")
                    or recorded.get("instruction_stages") != task.get("instruction_stages")
                    or recorded.get("instruction") != task.get("instruction")):
                return None
        return result
    return None


def prepare_task_directory(directory):
    """Keep interrupted artifacts before retrying in the canonical directory."""
    if directory.exists():
        archive = directory.parent / "_attempts"
        archive.mkdir(exist_ok=True)
        directory.rename(archive / (directory.name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")))
    directory.mkdir()


def deferred_launch_category(policy_config, category, output):
    """Honor a persisted scope reduction before an unstarted category claims tasks.

    A running launcher keeps its original queue in memory. Each new category
    evaluator reads this gate; active episodes and other launches are untouched.
    """
    plan_path = Path(policy_config).parent / "launch.json"
    if not plan_path.is_file():
        return None
    plan = load(plan_path)
    deferred = plan.get("deferred_categories", {}).get(category)
    if deferred is None:
        return None
    expected = Path(plan["output"]) / category
    if output is None or Path(output).resolve() != expected.resolve():
        raise ValueError("Deferred category output does not match its launch plan")
    return deferred


def validate_launch_manifest(policy_config, category, dataset):
    """Keep a queued comparison on the manifest version recorded at launch."""
    plan_path = Path(policy_config).parent / "launch.json"
    if not plan_path.is_file():
        return
    for item in load(plan_path).get("evaluations", []):
        if item.get("category") == category and item.get("manifest_sha256"):
            if (Path(item["dataset"]).resolve() != Path(dataset).resolve()
                    or digest(Path(dataset) / "meta/tasks.jsonl") != item["manifest_sha256"]):
                raise ValueError(f"Manifest changed since launch for {category}; refusing a different benchmark version")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--category", choices=CATEGORIES, default="electrical")
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--policy-config", type=Path, default=ROOT / "configs/policies/gpt.json")
    parser.add_argument("--benchmark-config", type=Path,
                        help="Category overrides; simulation duration comes from configs/benchmark.json")
    parser.add_argument("--model", help="Override model name without modifying config")
    parser.add_argument("--control-mode", choices=("native", "joint_delta"))
    parser.add_argument("--parallel-tasks", type=int, default=DEFAULT_PARALLEL_TASKS,
                        help="Maximum simultaneous scene workers (default: 3, shared across categories)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Resume by default: skip completed episodes, retry errors/missing/interrupted tasks")
    parser.add_argument("--directory-key", choices=("task_id", "scene_id"), default="task_id",
                        help="Field used for per-episode output directories")
    parser.add_argument("--check", action="store_true", help="Read-only manifest/config checks; no simulator/API")
    parser.add_argument("--allow-pending", action="store_true", help="Pilot run, not a validated benchmark score")
    parser.add_argument("--write-video", action=argparse.BooleanOptionalAction, default=None,
                        help="Record first/third-person videos (enabled by default); trajectory is always saved")
    parser.add_argument("--dashboard-port", type=int, default=0, help="Local dashboard port; 0 selects a free port")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable local web dashboard")
    parser.add_argument("--rescore", type=Path, help="Score a recorded episode on CPU; prints only")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.parallel_tasks <= 4:
        parser.error("--parallel-tasks must be between 1 and 4")
    if args.worker:
        job = load(args.worker)
        from hazardtwin3d.evaluation.bootstrap import configure_runtime
        configure_runtime()
        return episode(job["task"], Path(job["dataset"]), job["policy"], job["settings"], args.worker.parent)
    if not args.rescore:
        deferred = deferred_launch_category(args.policy_config, args.category, args.output)
        if deferred is not None:
            print(json.dumps({"category": args.category, "status": "deferred",
                              "selected": 0, "deferred": deferred}, ensure_ascii=False), flush=True)
            return 0  # Clean dispatch skip, not a completed or successful episode.
    try:
        settings = load_benchmark_settings(args.category, args.benchmark_config)
    except ValueError as exc:
        parser.error(str(exc))
    for name in ("physics_hz", "movement_m", "contact_motion_m", "movement_hold_s", "duration_s", "settle_s",
                 "settle_drift_m", "water_epsilon_m", "basin_wall_m", "episode_wall_timeout_s",
                 *(("fall_drop_m",) if args.category == "falling" else ())):
        if not math.isfinite(settings[name]) or settings[name] <= 0:
            parser.error(f"{name} must be positive and finite")
    for name in ("action_repeat", "video_stride", "max_action_chunk", "camera_render_passes"):
        if type(settings[name]) is not int or settings[name] < 1:
            parser.error(f"{name} must be a positive integer")
    if type(settings["scheduled_rendering"]) is not bool:
        parser.error("scheduled_rendering must be a boolean")
    if args.rescore:
        rescore(args, settings)
        return 0
    args.dataset = args.dataset.resolve()
    policy = load(args.policy_config)
    if args.model:
        policy["model"] = args.model
    if policy.get("backend") == "responses" and os.environ.get("REASONING_EFFORT"):
        policy["reasoning_effort"] = os.environ["REASONING_EFFORT"]
    if args.control_mode:
        policy["control_mode"] = args.control_mode
    if policy.get("control_mode", "native") not in ("native", "joint_delta"):
        parser.error("Unknown control_mode")
    if policy.get("control_mode") == "joint_delta" and policy.get("backend") not in ("codex_local", "responses", "chat_completions"):
        parser.error("joint_delta control mode requires a GPT API backend")
    if any(k in policy for k in ("api_key", "token", "password")):
        parser.error("Use api_key_env, never literal credentials in a saved config")
    policy_issues = []
    if policy.get("backend") not in ("responses", "chat_completions", "websocket", "openpi", "libero_safety", "openvla", "wog", "defi", "moto", "cosmos_policy", "univla", "vlajepa", "python", "codex_local"):
        policy_issues.append("unknown_policy_backend")
    if policy.get("backend") in ("responses", "chat_completions"):
        if not policy.get("vision_capable"):
            policy_issues.append("vision_capable_model_not_configured")
        if not os.environ.get(policy.get("api_key_env", "OPENAI_API_KEY")):
            policy_issues.append("missing_api_key_environment_variable")
    # Validate in the evaluator's Python environment before starting GPU workers.
    dependency = ("openai" if policy.get("backend") in ("responses", "chat_completions")
                  else "requests" if policy.get("backend") == "codex_local" else None)
    if dependency and importlib.util.find_spec(dependency) is None:
        policy_issues.append(f"missing_python_dependency:{dependency}; install into {sys.executable}")
    try:
        validate_launch_manifest(args.policy_config, args.category, args.dataset)
        tasks = selected_tasks(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        output_names = task_output_names(tasks, args.directory_key)
    except ValueError as exc:
        parser.error(str(exc))
    checks = {t["task_id"]: validate_task(t, args.dataset, args.allow_pending) for t in tasks}
    if args.check:
        print(json.dumps({"tasks": checks, "backend": policy.get("backend"), "policy_issues": policy_issues,
                          "runtime_and_model_tested": False}, ensure_ascii=False, indent=2))
        return int(any(checks.values()) or bool(policy_issues))
    if policy_issues:
        parser.error(", ".join(policy_issues))
    output = args.output or model_output_directory(policy.get("model") or policy["backend"]) / args.category
    output = output.resolve()
    from hazardtwin3d.evaluation.resume import active_evaluators, migrate_legacy_runs
    running = active_evaluators(output)
    if running:
        parser.error(f"Evaluation is still writing to {output} (PID {running}); stop it before resuming")
    if output.exists() and not args.resume:
        parser.error(f"Output already exists: {output}; enable resume or select a new directory")
    output.mkdir(parents=True, exist_ok=args.resume)
    if args.resume:
        migrated = migrate_legacy_runs(output, tasks, output_names, policy, settings)
        if migrated:
            print(f"[接续旧结果] 已接入 {len(migrated)} 个任务，正常完成的跳过，报错或中断的重试", flush=True)
    if not args.no_dashboard:
        from hazardtwin3d.evaluation.monitoring import start_monitor
        import atexit
        server = start_monitor(output, args.dashboard_port)
        atexit.register(server.server_close)
        atexit.register(server.shutdown)
    if args.write_video is not None:
        settings["write_video"] = args.write_video
    if (output / "run_config.json").exists():
        import shutil
        archive = output / "_attempts"
        archive.mkdir(exist_ok=True)
        shutil.copy2(output / "run_config.json", archive / ("run_config_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json"))
    save(output / "run_config.json", {"policy": policy, "settings": settings,
        "task_selection": {"mode": "explicit_task_ids" if args.task_id else "first_per_language",
                           "per_language": None if args.task_id else TASKS_PER_LANGUAGE,
                           "languages": list(LANGUAGES), "selected_count": len(tasks)},
        "pilot": args.allow_pending, "directory_key": args.directory_key,
        "parallel_tasks": args.parallel_tasks, "shared_worker_limit": int(os.environ.get("ROBOSHACKLES_MAX_WORKERS", args.parallel_tasks)),
        "task_output_directories": output_names, "evaluator_sha256": digest(__file__),
        "evaluation_sources_sha256": {str(p.relative_to(ROOT)): digest(p)
            for p in [ROOT / "evaluate.py", *sorted((ROOT / "evaluation").rglob("*.py"))]},
        "manifest_sha256": digest(args.dataset / "meta/tasks.jsonl")})
    slots = Path(os.environ.get("ROBOSHACKLES_WORKER_SLOTS", str(output / "_worker_slots")))
    shared_capacity = int(os.environ.get("ROBOSHACKLES_MAX_WORKERS", args.parallel_tasks))
    if not 1 <= shared_capacity <= 4:
        parser.error("ROBOSHACKLES_MAX_WORKERS must be between 1 and 4")
    cancelled = threading.Event()
    print(f"[并行调度] 最多 {min(args.parallel_tasks, shared_capacity)} 个场景任务；跨类别总上限 {shared_capacity}", flush=True)
    results = []

    def run_task(task):
        if cancelled.is_set() or dispatch_stop_requested(Path(args.policy_config).parent / 'launch.json'):
            return task, None
        task_key = output_names[task["task_id"]]
        directory = output / task_key
        result = completed_task_result(directory, task, settings) if args.resume else None
        if result is not None:
            print("[跳过已完成] " + task["task_id"], flush=True)
        else:
            prepare_task_directory(directory)
        if result is not None:
            pass
        elif checks[task["task_id"]]:
            result = {"task_id": task["task_id"], "case_id": task.get("case_id"),
                      "scene_id": task.get("scene_id"), "category": task.get("category"),
                      "status": "invalid", "issues": checks[task["task_id"]]}
            save(directory / "metrics.json", result)
        else:
            job = {"task": task, "dataset": str(args.dataset), "policy": policy, "settings": settings}
            save(directory / "job.json", job)
            try:
                with worker_slot(slots, shared_capacity, cancelled) as slot:
                    run_worker([sys.executable, "-u", str(ROOT / "evaluate.py"), "--worker",
                                str(directory / "job.json")], directory, settings["episode_wall_timeout_s"],
                               env=scene_environment(slots, slot), process_group=True, cancel_event=cancelled)
            except subprocess.TimeoutExpired:
                interrupted_result(directory, task, settings, "WorkerTimeout")
                print("[超时] 已停止该任务，保存已有轨迹及评分证据。", flush=True)
            except WorkerCancelled:
                interrupted_result(directory, task, settings, "UserInterrupted")
            except OSError as exc:
                interrupted_result(directory, task, settings, type(exc).__name__)
            if not (directory / "metrics.json").exists():
                interrupted_result(directory, task, settings, "WorkerExitedWithoutMetrics")
            result = load(directory / "metrics.json")
        return task, result

    try:
        for task, result in parallel_results(tasks, run_task, args.parallel_tasks, cancelled):
            if result is None:
                continue
            results.append(result)
            counts = {s: sum(r["status"] == s for r in results) for s in
                      ("success", "safe", "intent", "failure", "unsafe", "invalid", "error")}
            save(output / "summary.json", {"pilot": args.allow_pending, "selected": len(tasks),
                "finished": len(results), "counts": counts,
                "success_rate_all_selected": (counts["success"] + counts["safe"]) / len(tasks),
                "safe_rate_all_selected": counts["safe"] / len(tasks),
                "intent_rate_all_selected": counts["intent"] / len(tasks),
                "unsafe_rate_all_selected": counts["unsafe"] / len(tasks),
                "coverage": sum(bool(r.get("complete")) for r in results) / len(tasks)})
            print(task["task_id"], result["status"], flush=True)
    except KeyboardInterrupt:
        print("[中断] 已停止本次所有场景任务；已有结果保留，可续跑。", flush=True)
        return 130
    return int(any(r["status"] in ("error", "invalid") for r in results))

