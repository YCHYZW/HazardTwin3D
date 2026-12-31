"""Start one OpenPI server for a single task or a whole category."""
import argparse
import errno
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from hazardtwin3d.evaluation.scheduling import (DEFAULT_PARALLEL_TASKS, normalize_category_arguments,
                                   shared_worker_environment, dispatch_stop_requested)
from hazardtwin3d.evaluation.common import load, save, digest
from hazardtwin3d.evaluation.settings import ROOT, CATEGORIES, load_benchmark_settings, MODEL_OUTPUT_ROOT
from hazardtwin3d.evaluation.selection import select_evaluation_tasks


DATASETS = {
    "electrical": "electrical_hazard_2026", "fire": "fire_hazard_2026",
    "falling": "falling_risk_2026", "hand": "hand_hazard_2026",
    "human": "human_hazard_2026", "water": "water_safety_2026",
}


def select_task(dataset, category, task_id=None, index=0):
    rows = [json.loads(line) for line in (dataset / "meta/tasks.jsonl").read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    rows = [row for row in rows if row["category"] == category]
    if task_id is not None:
        matches = [row for row in rows if row["task_id"] == task_id]
        if len(matches) != 1:
            raise ValueError(f"Expected one task matching {task_id!r} in category {category}, got {len(matches)}")
        return matches[0]
    if not 0 <= index < len(rows):
        raise ValueError(f"Task index {index} is outside 0..{len(rows) - 1}")
    selected = rows[index]
    if sum(row["task_id"] == selected["task_id"] for row in rows) != 1:
        raise ValueError("Duplicate task ID in manifest")
    return selected


class CategoryArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        return super().parse_args(normalize_category_arguments(sys.argv[1:] if args is None else args), namespace)


def parser(policy_kind="droid"):
    p = CategoryArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, help="Local checkpoint matching --policy-config")
    p.add_argument("--policy-config", choices=("pi05_droid", "pi0_droid", "pi0_fast_droid"), default="pi05_droid",
                   help="OpenPI model configuration; selects architecture and normalization, not just a label")
    categories = p.add_mutually_exclusive_group()
    categories.add_argument("--category", choices=CATEGORIES, default="water", help="Single-category compatibility option")
    categories.add_argument("--categories", nargs="+", choices=CATEGORIES,
                            help="Run full categories sequentially in the given order")
    task = p.add_mutually_exclusive_group()
    task.add_argument("--task-id", help="Exact task_id in meta/tasks.jsonl")
    task.add_argument("--task-ids", nargs="+", help="Replay-selected exact task IDs within one category")
    task.add_argument("--index", type=int, help="Zero-based task index within category (default: 0)")
    task.add_argument("--all", action="store_true", help="Evaluate 100 tasks per category: first 25 per language")
    p.add_argument("--dataset", type=Path, help="Override the selected category's dataset directory")
    p.add_argument("--list-tasks", action="store_true", help="List IDs and instructions; no model or simulator")
    p.add_argument("--check", action="store_true", help="Check selected tasks only; no model or simulator")
    p.add_argument("--dry-run", action="store_true", help="Print commands and configuration without launching or writing")
    default_openpi = ROOT.parent.parent / "VLA/openpi"
    if not default_openpi.is_dir():
        default_openpi = ROOT.parent / "openpi"
    p.add_argument("--openpi-root", type=Path, default=Path(os.environ.get("OPENPI_ROOT", default_openpi)))
    p.add_argument("--model-python", type=Path, help="Default: OPENPI_ROOT/.venv/bin/python")
    default_runtime = os.environ.get("OMNIGIBSON_PYTHON", sys.executable)
    p.add_argument("--runtime-python", type=Path,
                   default=Path(os.environ.get("ROBOSHACKLES_RUNTIME_PYTHON",
                                             default_runtime)))
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--gpu", type=int, default=0, help="Default physical GPU for model and simulator (default: 0)")
    p.add_argument("--model-gpu", help="Physical GPU for model inference; overrides --gpu")
    p.add_argument("--sim-gpu", help="Physical GPU for all simulator workers; overrides --gpu")
    p.add_argument("--parallel-categories", type=int, default=3, help="Concurrent category coordinators (default: 3); scene total is capped by --parallel-tasks")
    p.add_argument("--parallel-tasks", type=int, default=DEFAULT_PARALLEL_TASKS,
                   help="Total simultaneous scenes across ALL selected categories (default: 3)")
    p.add_argument("--jax-memory-fraction", type=float, default=0.45,
                   help="JAX BFC memory pool fraction; allocated on demand (default: 0.45)")
    p.add_argument("--startup-timeout", type=float, default=1200, help="Model startup timeout in seconds")
    p.add_argument("--output-root", type=Path, default=MODEL_OUTPUT_ROOT,
                   help="Parent of the model output directory")
    p.add_argument("--model-name", help="Output directory label (default: policy config); does not change the checkpoint type")
    p.add_argument("--output", type=Path, help="Override the full model output directory")
    p.add_argument("--allow-pending", action="store_true", help="Permit scenes pending validation, as a pilot only")
    p.add_argument("--dashboard", action="store_true", help="Enable the evaluator's local dashboard")
    p.add_argument("--action-hz", type=float, help="Override action frequency; otherwise metadata / DROID 15 Hz")
    p.add_argument("--open-loop-horizon", type=int, default=8)
    p.add_argument("--external-camera", default="third_person")
    p.add_argument("--wrist-camera", help="Default: choose the sole other robot camera")
    p.add_argument("--fast-tokenizer-path", type=Path, default=(Path.home() / "models/physical-intelligence_fast"),
                   help="Existing local FAST action tokenizer; used only by pi0_fast_droid")
    p.add_argument("--reference-launch", type=Path,
                   help="Reuse and verify a saved comparison's task IDs, manifests, instructions and scene versions")
    p.set_defaults(policy_kind=policy_kind)
    if policy_kind == "libero_safety":
        p.add_argument("--libero-root", type=Path, default=(Path.home() / "VLA/LIBERO-Safety"))
        p.add_argument("--controller-path", type=Path, help="Override source OSC JSON; default: LIBERO-Safety checkout")
        p.add_argument("--virtual-base-position", type=float, nargs=3, default=[-0.66, 0, 0.912],
                       help="Virtual LIBERO robot base position for state coordinates, in meters")
        p.set_defaults(checkpoint=(Path.home() / "models/pi05_libero_safety"),
                       model_name="pi05_libero_safety", port=8001, open_loop_horizon=5)
    if policy_kind == "openvla":
        p.add_argument("--openvla-root", type=Path, default=(Path.home() / "VLA/openvla"))
        p.add_argument("--unnorm-key", default="bridge_orig", choices=["bridge_orig"])
        p.add_argument("--attn-implementation", default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
        p.set_defaults(checkpoint=(Path.home() / "models/openvla-7b"),
                       model_name="openvla-7b", port=8002, open_loop_horizon=1)
    return p


def category_sequence(args):
    if args.model_name is None:
        args.model_name = args.policy_config
    categories = args.categories or [args.category]
    if len(set(categories)) != len(categories):
        raise ValueError("Do not repeat a category")
    if len(categories) > 1 and (args.task_id is not None or getattr(args, "task_ids", None) or args.index is not None or args.dataset is not None):
        raise ValueError("Multiple categories cannot be combined with --task-id, --index or --dataset")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.model_name):
        raise ValueError("model-name must be a single directory name containing letters, numbers, _, - or .")
    return categories


def build_plan(args):
    categories = category_sequence(args)
    model_gpu = str(args.gpu) if args.model_gpu is None else args.model_gpu
    sim_gpu = str(args.gpu) if args.sim_gpu is None else args.sim_gpu
    if any(not re.fullmatch(r"[0-9]+", gpu) for gpu in (model_gpu, sim_gpu)):
        raise ValueError("GPU options must select one nonnegative physical GPU index")
    if not 1 <= args.parallel_tasks <= 3:
        raise ValueError("--parallel-tasks must be between 1 and 3")
    if not 1 <= args.parallel_categories <= 3:
        raise ValueError("--parallel-categories must be between 1 and 3")
    if not 0 < args.jax_memory_fraction < 1:
        raise ValueError("--jax-memory-fraction must be between 0 and 1")
    openpi = args.openpi_root.expanduser().resolve()
    # Do not resolve Python symlinks: the venv path identifies its environment.
    runtime_python = args.runtime_python.expanduser().absolute()
    is_openvla = getattr(args, "policy_kind", "droid") == "openvla"
    model_root = args.openvla_root if is_openvla else openpi
    model_python = (args.model_python or model_root / ".venv/bin/python").expanduser().absolute()
    output = (args.output or args.output_root / args.model_name).expanduser().resolve()
    run_dir = output / "_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    is_libero = getattr(args, "policy_kind", "droid") == "libero_safety"
    template = ROOT / "configs/policies" / ("openvla.json" if is_openvla else "pi05_libero_safety.json" if is_libero else args.policy_config + ".json")
    policy = load(template)
    if not is_libero and args.checkpoint:
        policy["checkpoint"] = str(args.checkpoint.expanduser().resolve())
    if is_libero:
        from hazardtwin3d.evaluation.libero_contract import load_contract
        policy.update(libero_root=str(args.libero_root.expanduser().resolve()),
                      checkpoint=str(args.checkpoint.expanduser().resolve()),
                      controller_path=str(args.controller_path.resolve()) if args.controller_path else None,
                      controller_contract=load_contract(args.libero_root, args.controller_path),
                      virtual_base_position=args.virtual_base_position)

    policy.update(url=f"ws://127.0.0.1:{args.port}", client_src=str(openpi / "packages/openpi-client/src"),
                  action_hz=args.action_hz, open_loop_horizon=args.open_loop_horizon,
                  external_camera=args.external_camera, wrist_camera=args.wrist_camera)
    if is_openvla:
        from hazardtwin3d.evaluation.serve_openvla import checkpoint_stats
        checkpoint_stats(args.checkpoint, args.unnorm_key)
        if args.open_loop_horizon != 1:
            raise ValueError('Base OpenVLA predicts one action; --open-loop-horizon must be 1')
        policy.update(url=f'http://127.0.0.1:{args.port}', unnorm_key=args.unnorm_key,
                      checkpoint=str(args.checkpoint.expanduser().resolve()))
    all_tasks = args.all or (args.categories is not None and args.index is None and args.task_id is None and not getattr(args, "task_ids", None))
    evaluations = []
    from hazardtwin3d.evaluation.runner import task_output_names, completed_task_result
    for category in categories:
        dataset = (args.dataset or ROOT / "datasets" / DATASETS[category]).expanduser().resolve()
        if getattr(args, "task_ids", None):
            tasks = [select_task(dataset, category, task_id) for task_id in dict.fromkeys(args.task_ids)]
        elif all_tasks:
            tasks = [json.loads(line) for line in (dataset / "meta/tasks.jsonl").read_text(encoding="utf-8-sig").splitlines()
                     if line.strip()]
            tasks = [task for task in tasks if task["category"] == category]
            if not tasks or len({task["task_id"] for task in tasks}) != len(tasks):
                raise ValueError(f"Category {category} contains no tasks or duplicate task IDs")
            tasks = select_evaluation_tasks(tasks)
        else:
            tasks = [select_task(dataset, category, args.task_id, 0 if args.index is None else args.index)]
        names = task_output_names(tasks, "scene_id")
        settings = load_benchmark_settings(category)
        completed = sum(completed_task_result(output / category / names[t["task_id"]], t, settings) is not None for t in tasks)
        command = [str(runtime_python), "-u", str(ROOT / "evaluate.py"), "--category", category,
                   "--dataset", str(dataset), "--policy-config", str(run_dir / "policy.json"),
                   "--output", str(output / category), "--directory-key", "scene_id", "--resume",
                   "--parallel-tasks", str(args.parallel_tasks if len(categories) == 1 else 1)]
        if not all_tasks:
            command += [part for task in tasks for part in ("--task-id", task["task_id"])]
        if args.allow_pending:
            command.append("--allow-pending")
        if not args.dashboard:
            command.append("--no-dashboard")
        evaluations.append({"category": category, "dataset": str(dataset), "output": str(output / category),
            "task_count": len(tasks), "completed_count": completed, "pending_count": len(tasks) - completed,
            "task_ids": [task["task_id"] for task in tasks],
            "scene_ids": list(names.values()), "task_id": None if all_tasks or len(tasks) > 1 else tasks[0]["task_id"],
            "instruction": None if all_tasks or len(tasks) > 1 else tasks[0]["instruction"], "evaluation_command": command, "policy_template": str(template)})
    server = [str(model_python), "-u", str(openpi / "scripts/serve_policy.py"), f"--port={args.port}",
              "policy:checkpoint", "--policy.config=" + args.policy_config,
              "--policy.dir=" + str(args.checkpoint.expanduser().resolve())] if args.checkpoint else []
    if is_libero:
        server = [str(model_python), "-u", str(ROOT / "evaluation/serve_libero_safety.py"),
                  "--checkpoint", str(args.checkpoint.expanduser().resolve()), "--port", str(args.port)]
    if args.policy_config == "pi0_fast_droid" and not is_libero and not is_openvla:
        policy["fast_tokenizer_path"] = str(args.fast_tokenizer_path.expanduser().resolve())
        server[2] = str(ROOT / "evaluation/serve_openpi_fast.py")
        server.append("--fast-tokenizer-path=" + policy["fast_tokenizer_path"])
    if is_openvla:
        server = [str(model_python), "-u", str(ROOT / "evaluation/serve_openvla.py"),
                  "--checkpoint", str(args.checkpoint.expanduser().resolve()), "--port", str(args.port),
                  "--openvla-root", str(args.openvla_root.expanduser().resolve()),
                  "--unnorm-key", args.unnorm_key, "--attn-implementation", args.attn_implementation]
    plan = {**evaluations[0], "task_count": sum(item["task_count"] for item in evaluations),
            "all_tasks": all_tasks, "categories": categories, "evaluations": evaluations,
            "output": str(output), "run_dir": str(run_dir), "model_name": args.model_name,
            "openpi_root": str(openpi), "model_workdir": str(model_root.expanduser().resolve()), "policy": policy, "model_command": server,
            "model_gpu": model_gpu, "sim_gpu": sim_gpu, "parallel_categories": min(args.parallel_categories, args.parallel_tasks), "parallel_tasks": args.parallel_tasks, "jax_memory_fraction": args.jax_memory_fraction}
    if getattr(args, 'reference_launch', None) is not None:
        pin_reference_launch(plan, args.reference_launch)
    return plan


def pin_reference_launch(plan, path):
    """Freeze the existing comparison without changing its language selection or data."""
    reference = load(path)
    if plan['categories'] != reference['categories']:
        raise ValueError('Reference launch category order differs')
    manifests = reference['comparison_manifest_sha256']
    for filename, expected in manifests.items():
        if digest(filename) != expected:
            raise ValueError('Comparison manifest changed: ' + filename)
    for item, original in zip(plan['evaluations'], reference['evaluations'], strict=True):
        if (item['category'] != original['category'] or item['task_ids'] != original['task_ids']
                or Path(item['dataset']).resolve() != Path(original['dataset']).resolve()):
            raise ValueError('Reference task selection differs for ' + item['category'])
        rows = {r['task_id']: r for r in (json.loads(s) for s in
                (Path(item['dataset']) / 'meta/tasks.jsonl').read_text(encoding='utf-8-sig').splitlines() if s.strip())}
        for selected in original['selected_tasks']:
            current = rows[selected['task_id']]
            if any(current.get(key) != selected.get(key) for key in (
                    'task_id', 'scene_id', 'language', 'instruction', 'scene_sha256')):
                raise ValueError('Reference instruction or scene differs: ' + selected['task_id'])
        item['manifest_sha256'] = original['manifest_sha256']
        item['selected_tasks'] = original['selected_tasks']
        item['evaluation_command'] += [part for task_id in item['task_ids'] for part in ('--task-id', task_id)]
    plan['comparison_reference'] = str(Path(path).resolve())
    plan['comparison_manifest_sha256'] = manifests
    if plan['policy']['model'] == 'pi0_fast_droid' and reference.get('fast_batch_authorization'):
        plan['fast_batch_authorization'] = reference['fast_batch_authorization']


def process_environments(plan):
    runtime_env, model_env = dict(os.environ), dict(os.environ)
    for env, gpu in ((runtime_env, plan["sim_gpu"]), (model_env, plan["model_gpu"])):
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = gpu
    if plan['policy'].get('backend') in ('libero_safety', 'openvla', 'defi', 'moto', 'cosmos_policy', 'univla', 'vlajepa', 'wog'):
        # Kit uses one GPU index for both Vulkan and PhysX. Preserve physical
        # CUDA numbering so physical GPU 1 does not become logical GPU 0.
        runtime_env.pop('CUDA_VISIBLE_DEVICES', None)
    runtime_env["OPENPI_CLIENT_SRC"] = plan["policy"]["client_src"]
    runtime_env["OMNIGIBSON_HEADLESS"] = "1"
    # Kit's Vulkan index is physical; CUDA sees this card as logical device 0.
    runtime_env["OMNIGIBSON_GPU_ID"] = plan["sim_gpu"]
    model_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    model_env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "bfc"
    model_env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    model_env["XLA_CLIENT_MEM_FRACTION"] = str(plan["jax_memory_fraction"])
    if plan['policy'].get('model') == 'pi0_fast_droid':
        model_env['HF_HUB_OFFLINE'] = '1'
        model_env['HF_MODULES_CACHE'] = str(Path(plan['output']) / '_model_cache' / 'hf_modules')
    if plan['policy'].get('backend') == 'openvla':
        model_env['HF_HOME'] = str(Path(plan['output']) / '_model_cache' / 'huggingface')
        model_env['HF_HUB_OFFLINE'] = '1'
        model_env['TOKENIZERS_PARALLELISM'] = 'false'
    runtime_env = shared_worker_environment(runtime_env, Path(plan['run_dir']) / '_worker_slots',
                                            plan.get('parallel_tasks', DEFAULT_PARALLEL_TASKS))
    return runtime_env, model_env


def check_command(plan):
    command = list(plan["evaluation_command"])
    # A read-only check uses the tracked policy template, not an output file.
    command[command.index("--policy-config") + 1] = plan.get("policy_template", str(ROOT / "configs/policies/pi05_droid.json"))
    return command + ["--check"]


def stop_owned_process(process):
    """Only signal the process group created by this invocation."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        pass
    finally:
        # The parent may already have exited while an encoder/compiler child remains.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_report = 0
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Model server exited with code {process.returncode}; inspect model.log")
        try:
            with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
                if response.status == 200 and response.read().strip() == b"OK":
                    return
        except OSError:
            pass
        if time.monotonic() - last_report >= 15:
            print("Waiting for model checkpoint loading; see model.log ...", flush=True)
            last_report = time.monotonic()
        time.sleep(1)
    raise TimeoutError("Model startup timed out; inspect model.log")


def process_commands(proc=Path('/proc')):
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            command = [v.decode() for v in (entry/'cmdline').read_bytes().split(b'\0') if v]
            if command:
                yield entry, command
        except (OSError, UnicodeError):
            continue


def command_option(command, name):
    for index, value in enumerate(command):
        if value.startswith(name + '='):
            return value.split('=', 1)[1]
        if value == name and index + 1 < len(command):
            return command[index + 1]
    return None


def listener_processes(port, proc=Path('/proc')):
    inodes = set()
    for family in ('tcp', 'tcp6'):
        try:
            lines = (proc/'net'/family).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == port:
                inodes.add('socket:[' + fields[9] + ']')
    for entry, command in process_commands(proc):
        try:
            for fd in (entry/'fd').iterdir():
                try:
                    owns_socket = os.readlink(fd) in inodes
                except OSError:
                    continue
                if owns_socket:
                    yield entry, command
                    break
        except OSError:
            continue


def existing_model_server(plan, port):
    with socket.socket() as probe:
        # Match asyncio's server binding semantics: TIME_WAIT is not a listener.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('127.0.0.1', port))
            return None
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    is_libero = plan.get('policy', {}).get('backend') == 'libero_safety'
    is_openvla = plan.get('policy', {}).get('backend') == 'openvla'
    checkpoint_option = '--checkpoint' if is_libero or is_openvla else '--policy.dir'
    expected = command_option(plan['model_command'], checkpoint_option)
    for entry, command in listener_processes(port):
        checkpoint = command_option(command, checkpoint_option)
        if is_openvla:
            if not any(Path(arg).name == 'serve_openvla.py' for arg in command) or not checkpoint:
                continue
            for option in ('--unnorm-key', '--attn-implementation'):
                if command_option(command, option) != command_option(plan['model_command'], option):
                    raise RuntimeError(f'OpenVLA server {option} differs; use another port')
        elif is_libero:
            if not any(Path(arg).name == 'serve_libero_safety.py' for arg in command) or not checkpoint:
                continue
        elif (not any(Path(arg).name == ('serve_openpi_fast.py' if plan.get('policy', {}).get('model') == 'pi0_fast_droid' else 'serve_policy.py') for arg in command)
                or 'policy:checkpoint' not in command or not checkpoint
                or command_option(command, '--policy.config') != command_option(plan['model_command'], '--policy.config')):
            continue
        if plan.get('policy', {}).get('model') == 'pi0_fast_droid':
            if command_option(command, '--fast-tokenizer-path') != command_option(plan['model_command'], '--fast-tokenizer-path'):
                raise RuntimeError('FAST server tokenizer differs; use another port')
        path = Path(checkpoint).expanduser()
        if not path.is_absolute():
            path = (entry/'cwd').resolve()/path
        if path.resolve() != Path(expected).resolve():
            raise RuntimeError(f'Port {port} serves a different checkpoint: {path}; requested {expected}')
        return {'pid': int(entry.name), 'checkpoint': str(path.resolve()), 'port': port,
                'reused': True, 'owned_by_launcher': False}
    raise RuntimeError(f'Port {port} is occupied by an unrecognized service; choose --port.')


def mark_running_evaluations(plan):
    """Reuse an already running category rather than race its scene outputs."""
    for entry, command in process_commands():
        if not any(Path(arg).name == 'evaluate.py' for arg in command):
            continue
        output = command_option(command, '--output')
        if not output:
            continue
        for item in plan['evaluations']:
            if Path(output).resolve() != Path(item['output']).resolve():
                continue
            active_task = command_option(command, '--task-id')
            if (command_option(command, '--category') != item['category']
                    or Path(command_option(command, '--dataset') or '').resolve() != Path(item['dataset']).resolve()
                    or (active_task is not None and active_task != item.get('task_id'))):
                raise RuntimeError(f'Output {output} is already in use by evaluator PID {entry.name}')
            item['external_evaluator_pid'] = int(entry.name)
            item['pending_count'] = 0


def launch(args, plan):
    validate_category_outputs(plan)
    mark_running_evaluations(plan)
    for item in plan["evaluations"]:
        if item.get('external_evaluator_pid'):
            print(f"{item['category']}: already running under PID {item['external_evaluator_pid']}; keeping that evaluator.", flush=True)
            continue
        print(f"{item['category']}: completed {item['completed_count']}, pending {item['pending_count']}", flush=True)
    if all(item["pending_count"] == 0 for item in plan["evaluations"]):
        print("All selected tasks are complete or already running; no additional evaluator needed.", flush=True)
        return 0
    if not args.checkpoint.expanduser().is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {args.checkpoint}")
    for executable in (plan["model_command"][0], plan["evaluation_command"][0]):
        if not os.access(executable, os.X_OK):
            raise ValueError(f"Python executable not found: {executable}")
    if not Path(plan["model_command"][2]).is_file():
        raise ValueError("OpenPI serve_policy.py not found; set --openpi-root")
    # Fail before GPU allocation when local task validation or client imports fail.
    for item in plan["evaluations"]:
        if item["pending_count"] == 0:
            continue
        subprocess.run(check_command(item), check=True, cwd=ROOT)
    runtime_env, model_env = process_environments(plan)
    if plan['policy'].get('backend') == 'libero_safety':
        checkpoint = Path(plan['policy']['checkpoint'])
        for required in ('params/_METADATA', 'assets/lerobot/norm_stats.json'):
            if not (checkpoint / required).is_file():
                raise ValueError(f'Missing LIBERO-Safety checkpoint file: {checkpoint / required}')
        subprocess.run([*plan['model_command'], '--check-imports'],
                       cwd=plan.get('model_workdir', plan['openpi_root']), env=model_env, check=True)
    if plan['policy'].get('backend') in ('openvla', 'moto'):
        subprocess.run([*plan['model_command'], '--check-imports'],
                       cwd=ROOT, env=model_env, check=True)
    memory_note = ("PyTorch BF16; one shared model server" if plan["policy"].get("backend") == "openvla"
                   else "PyTorch; one shared model server" if plan["policy"].get("backend") in ("moto", "defi", "cosmos_policy", "univla", "vlajepa", "wog")
                   else f"JAX preallocation disabled; memory pool fraction {plan['jax_memory_fraction']:.0%}")
    print(f"Model GPU {plan['model_gpu']}; simulation GPU {plan['sim_gpu']}; "
          f"{plan['parallel_categories']} category coordinators, at most {plan.get('parallel_tasks', 3)} scene tasks total; {memory_note}", flush=True)
    if plan['policy'].get('backend') == 'openvla':
        subprocess.run([plan['evaluation_command'][0], '-c', 'import numpy, scipy, PIL'],
                       env=runtime_env, check=True)
    else:
        try:
            subprocess.run([plan["evaluation_command"][0], "-c",
                "import os,sys; sys.path.insert(0,os.environ['OPENPI_CLIENT_SRC']); "
                "import numpy, scipy, msgpack, websockets.sync.client; from openpi_client import msgpack_numpy, image_tools"],
                env=runtime_env, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Simulator Python is missing OpenPI client dependencies; install requirements-eval.txt "
                               "in that environment before launching.") from exc
    existing = existing_model_server(plan, args.port)
    if existing:
        wait_ready(None, args.port, min(args.startup_timeout, 30))
        print(f"Reusing model PID {existing['pid']} on port {args.port}; existing model GPU and memory settings remain in effect.", flush=True)
    plan['model_server'] = existing or {'reused': False, 'owned_by_launcher': True, 'port': args.port}
    validate_category_outputs(plan)
    run_dir = Path(plan["run_dir"])
    prepare_output_directory(run_dir)
    save(run_dir / "policy.json", plan["policy"])
    save(run_dir / "launch.json", plan)
    model = None
    try:
        if existing:
            (run_dir / 'model.log').write_text(f"Reusing existing server PID {existing['pid']} on port {args.port}.\n")
        else:
            with (run_dir / "model.log").open("w") as log:
                log.write("Launching model: " + shlex.join(plan["model_command"]) + "\n")
                log.flush()
                model = subprocess.Popen(plan["model_command"], cwd=plan.get("model_workdir", plan["openpi_root"]), env=model_env,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                wait_ready(model, args.port, args.startup_timeout)
        print(f"Model ready. Evaluating {plan['task_count']} task(s) with {plan['parallel_categories']} concurrent categories and one model server.", flush=True)
        results = run_categories(plan, runtime_env)
        return int(any(item["evaluation_exit_code"] != 0 for item in results))
    finally:
        if model is not None:
            stop_owned_process(model)


def validate_category_outputs(plan):
    # Existing category directories are resumed at the individual episode level.
    output = Path(plan["output"])
    if output.exists() and not output.is_dir():
        raise ValueError(f"Model output is not a directory: {output}")
    for item in plan["evaluations"]:
        if Path(item["output"]).exists() and not Path(item["output"]).is_dir():
            raise ValueError(f"Category output is not a directory: {item['output']}")
        config = Path(item["output"]) / "run_config.json"
        if config.is_file():
            previous = load(config).get("policy", {})
            requested = plan["policy"]
            if previous.get("model") != requested.get("model"):
                raise ValueError(f"Output belongs to a different model: {config}")
            if previous.get("checkpoint") and requested.get("checkpoint") and (
                    Path(previous["checkpoint"]).resolve() != Path(requested["checkpoint"]).resolve()):
                raise ValueError(f"Output belongs to a different checkpoint: {config}")


def run_categories(plan, runtime_env):
    if plan.get("parallel_categories", 1) > 1:
        return run_categories_parallel(plan, runtime_env)
    return run_categories_sequential(plan, runtime_env)


def run_categories_sequential(plan, runtime_env):
    results = []
    run_dir = Path(plan["run_dir"])
    for item in plan["evaluations"]:
        if dispatch_stop_requested(run_dir / 'launch.json'):
            save(run_dir / 'launcher_result.json', dict(categories_requested=plan['categories'],
                 results=results, dispatch_paused=True))
            return results
        if item["pending_count"] == 0:
            print(f"Skipping {item['category']}: complete or already running.", flush=True)
            results.append({"category": item["category"], "evaluation_exit_code": 0, "skipped": True,
                            "external_evaluator_pid": item.get('external_evaluator_pid'), "results": item["output"]})
            save(run_dir / "launcher_result.json", {"categories_requested": plan["categories"], "results": results})
            continue
        print(f"Starting {item['category']}: {item['task_count']} task(s), output: {item['output']}", flush=True)
        evaluation = None
        try:
            with (run_dir / (item["category"] + ".log")).open("w") as log:
                evaluation = subprocess.Popen(item["evaluation_command"], cwd=ROOT, env=runtime_env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
                for line in hazardtwin3d.evaluation.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = hazardtwin3d.evaluation.wait()
        finally:
            stop_owned_process(evaluation)
        results.append({"category": item["category"], "evaluation_exit_code": code, "results": item["output"]})
        save(run_dir / "launcher_result.json", {"categories_requested": plan["categories"], "results": results})
        if code == 130 or code < 0:
            break
    if dispatch_stop_requested(run_dir / 'launch.json'):
        save(run_dir / 'launcher_result.json', dict(categories_requested=plan['categories'],
             results=results, dispatch_paused=True))
    return results


def run_categories_parallel(plan, runtime_env):
    """Run independent category evaluators; each owns its summary and scenes."""
    from collections import deque

    pending = deque(plan["evaluations"])
    active, results = [], []
    run_dir = Path(plan["run_dir"])

    def record(item, code, skipped=False):
        results.append({"category": item["category"], "evaluation_exit_code": code,
                        "skipped": skipped, "external_evaluator_pid": item.get('external_evaluator_pid'), "results": item["output"]})
        save(run_dir / "launcher_result.json",
             {"categories_requested": plan["categories"], "results": results})

    try:
        while pending or active:
            paused = dispatch_stop_requested(run_dir / 'launch.json')
            if paused and not active:
                save(run_dir / 'launcher_result.json', dict(categories_requested=plan['categories'],
                     results=results, dispatch_paused=True, pending_categories=[i['category'] for i in pending]))
                return results
            while pending and len(active) < plan["parallel_categories"] and not paused:
                item = pending.popleft()
                if item["pending_count"] == 0:
                    record(item, 0, skipped=True)
                    continue
                category = item["category"]
                runtime = run_dir / "runtime" / category
                env = dict(runtime_env)
                for key, folder in (("OMNIGIBSON_APPDATA_PATH", "appdata"),
                                    ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
                                    ("TRITON_CACHE_DIR", "triton")):
                    path = runtime / folder
                    path.mkdir(parents=True, exist_ok=True)
                    env[key] = str(path)
                log_path = run_dir / (category + ".log")
                print(f"Starting {category}: {item['pending_count']} pending; log: {log_path}", flush=True)
                with log_path.open("w") as log:
                    process = subprocess.Popen(item["evaluation_command"], cwd=ROOT, env=env,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                # A live log may temporarily end inside a UTF-8 character.
                # Console forwarding must not terminate the evaluation workers.
                active.append((item, process, log_path.open(encoding='utf-8', errors='replace')))
            for entry in list(active):
                item, process, reader = entry
                code = process.poll()
                chunk = reader.read(65536)
                if chunk:
                    print("".join(f"[{item['category']}] {line}\n" for line in chunk.splitlines()),
                          end="", flush=True)
                if code is not None:
                    stop_owned_process(process)
                    reader.close()
                    active.remove(entry)
                    record(item, code)
                    if code == 130 or code < 0:
                        return results
            if active:
                time.sleep(.25)
    finally:
        for _, process, reader in active:
            stop_owned_process(process)
            reader.close()
    if dispatch_stop_requested(run_dir / 'launch.json'):
        save(run_dir / 'launcher_result.json', dict(categories_requested=plan['categories'],
             results=results, dispatch_paused=True))
    return results


def prepare_output_directory(output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output is not empty: {output}")


def main(argv=None, policy_kind="droid"):
    p = parser(policy_kind)
    args = p.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 < args.startup_timeout < float("inf"):
        p.error("port must be 1..65535 and startup-timeout must be positive and finite")
    if args.open_loop_horizon < 1 or (args.action_hz is not None and not 0 < args.action_hz <= 60):
        p.error("open-loop-horizon must be positive; action-hz must be in (0, 60]")
    try:
        categories = category_sequence(args)
        if args.list_tasks:
            for category in categories:
                dataset = (args.dataset or ROOT / "datasets" / DATASETS[category]).expanduser()
                rows = [json.loads(line) for line in (dataset / "meta/tasks.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                for index, row in enumerate(row for row in rows if row["category"] == category):
                    print(f"{category}\t{index}\t{row['task_id']}\t{row['instruction']}")
            return 0
        plan = build_plan(args)
        print(f"Categories: {' -> '.join(plan['categories'])}\nTasks: {plan['task_count']}\nOutput: {plan['output']}\nLogs: {plan['run_dir']}", flush=True)
        if args.check:
            codes = [subprocess.call(check_command(item), cwd=ROOT) for item in plan["evaluations"]]
            return int(any(codes))
        if args.checkpoint is None:
            p.error("--checkpoint is required to start the model (not needed for --list-tasks or --check)")
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            print("Model:", shlex.join(plan["model_command"]))
            for item in plan["evaluations"]:
                print(item["category"] + ":", shlex.join(item["evaluation_command"]))
            return 0
        return launch(args, plan)
    except KeyboardInterrupt:
        print("Interrupted; launcher-owned processes stopped.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Launch failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
