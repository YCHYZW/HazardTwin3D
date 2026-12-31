#!/usr/bin/env python3
"""Re-simulate saved native actions to collect new evidence without a model server."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hazardtwin3d.evaluation.settings import CATEGORIES, load_benchmark_settings
from hazardtwin3d.evaluation.trajectory_replay import load_source
from hazardtwin3d.evaluation.scripts.rescore_results import discover_episodes, read, write, write_csv, scoring_revision


def signature(source):
    files = {}
    for name in ('job.json', 'initial_state.json', 'effective_scene_config.json', 'trajectory.jsonl'):
        stat = (source / name).stat()
        files[name] = [stat.st_size, stat.st_mtime_ns]
    from hazardtwin3d.evaluation.common import digest
    return dict(source=str(source.resolve()), files=files, scoring_revision=scoring_revision()[0],
                replay_revision={str(p.relative_to(ROOT)):digest(p) for p in [
                    ROOT/'evaluation/trajectory_replay.py', ROOT/'evaluation/runner.py',
                    ROOT/'evaluation/runtime.py', ROOT/'configs/benchmark.json',
                    *sorted((ROOT/'configs').glob('*safety.json'))]})


def worker(path):
    job = read(path)
    source = load_source(job['policy']['source_episode'], allow_partial=job['policy'].get('allow_partial', False))
    if signature(source['directory']) != job['replay_signature']:
        raise ValueError('Source or replay rules changed after scheduling')
    from hazardtwin3d.evaluation.bootstrap import configure_runtime
    configure_runtime()
    from hazardtwin3d.evaluation import runner
    from hazardtwin3d.evaluation.trajectory_replay import replay_runtime_class
    runner.OmniGibsonRuntime = replay_runtime_class(source)
    return runner.episode(job['task'], Path(job['dataset']), job['policy'], job['settings'], path.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', help='Recorded model directory or parent of models')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument('--task-id', help='Episode directory name')
    parser.add_argument('--output', type=Path, help='Optional separate output root; default: each source episode/replay')
    parser.add_argument('--workers', type=int, default=4, help='Concurrent episodes per model (default: 4)')
    parser.add_argument('--runtime-python', type=Path, default=Path(os.environ.get('ROBOSHACKLES_RUNTIME_PYTHON', sys.executable)))
    parser.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES (default: 0)')
    parser.add_argument('--check', action='store_true', help='Validate recorded files only; no simulation')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--allow-partial', action='store_true', help='Replay only recorded steps of a nonempty truncated trajectory')
    parser.add_argument('--allow-initial-state-mismatch', action='store_true',
                        help='Replay despite initial pose differences, retaining the comparison audit')
    parser.add_argument('--ignore-initial-robot-contacts', action=argparse.BooleanOptionalAction, default=True,
                        help='Treat existing initial robot contacts as baseline (default); new/repeated contacts still count')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker: return worker(args.worker)
    if args.root is None or not args.root.is_dir(): parser.error('An existing result root is required')
    args.root = args.root.resolve()
    if args.output is not None: args.output = args.output.resolve()
    if args.workers < 1: parser.error('--workers must be positive')
    report_root = args.output or ROOT/'outputs/_replays'
    if not args.runtime_python.is_file(): parser.error('Simulation Python executable not found')
    models = [args.root] if any((args.root/c).is_dir() for c in CATEGORIES) else sorted(
        p for p in args.root.iterdir() if p.is_dir() and not p.name.startswith('_')
        and any((p/c).is_dir() for c in CATEGORIES))
    if args.models:
        args.models = ['wog_bridge' if name == 'wog' else name for name in args.models]
        missing = set(args.models)-{p.name for p in models}
        if missing: parser.error('Unknown models: '+', '.join(sorted(missing)))
        by_name = {p.name:p for p in models}
        models = [by_name[name] for name in dict.fromkeys(args.models)]
    episodes = [(m,c,e) for m in models for c in args.categories for e in discover_episodes(m/c)
                if args.task_id is None or e.name == args.task_id]
    if not episodes: parser.error('No matching episodes')
    from hazardtwin3d.evaluation.monitoring import run_worker
    from hazardtwin3d.evaluation.scheduling import scene_environment, worker_slot, parallel_results
    from hazardtwin3d.evaluation.runner import completed_task_result, interrupted_result, prepare_task_directory
    errors = 0; rows = []
    cancelled = threading.Event()
    def replay_one(task):
        model, category, episode = task
        destination = (args.output/model.name/category/episode.relative_to(model/category)
                       if args.output else episode/'replay')
        if args.output and (destination.resolve() == episode.resolve() or episode.resolve() in destination.resolve().parents):
            raise ValueError('Custom replay output must be separate from the source episode')
        if not args.force and not args.check:
            try:
                cached = read(destination/'metrics.json')
            except (OSError, ValueError):
                cached = {}
            decisive_unsafe = (cached.get('status') == 'unsafe' and cached.get('unsafe') is True
                               and cached.get('first_unsafe_time_s') is not None)
            if ((decisive_unsafe or (cached.get('complete') is True and not cached.get('error_type')))
                    and cached.get('settings', {}).get('allow_partial_replay', False) == args.allow_partial
                    and cached.get('ignore_initial_robot_contacts', False) == args.ignore_initial_robot_contacts
                    and cached.get('settings', {}).get('allow_initial_state_mismatch', False) == args.allow_initial_state_mismatch
                    and cached.get('status') in ('safe', 'success', 'unsafe', 'intent', 'failure')):
                print('Skipped completed replay:', destination, flush=True)
                return 0, dict(model=model.name, category=category, instance=episode.name,
                    status=cached['status'], complete=True,
                    source_episode=str(episode), replay_episode=str(destination))
        try:
            source = load_source(episode, allow_partial=args.allow_partial)
            stamp = signature(episode)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print('Cannot replay:', episode, type(exc).__name__, str(exc), flush=True)
            return 1, None
        if args.check:
            print('Ready:', episode, len(source['actions']), 'physics actions', flush=True)
            return 0, None
        result = None
        if result is None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            prepare_task_directory(destination)
            job = copy.deepcopy(source['job'])
            defaults = load_benchmark_settings(category)
            job['settings'].update({k: defaults[k] for k in (
                'record_scene_states','stop_on_unsafe','unsafe_observation_s',
                'object_tip_angle_deg','object_tip_hold_s','object_drop_m')})
            # Replay collects native scene evidence without video rendering or encoding.
            job['settings'].update(action_repeat=1, max_action_chunk=32, write_video=False,
                scheduled_rendering=True)
            job['settings']['allow_partial_replay'] = args.allow_partial
            job['settings']['ignore_initial_robot_contacts'] = args.ignore_initial_robot_contacts
            job['settings']['allow_initial_state_mismatch'] = args.allow_initial_state_mismatch
            job['policy'] = {'backend':'python', 'factory':'hazardtwin3d.evaluation.trajectory_replay:RecordedActionPolicy',
                'source_episode':str(episode.resolve()), 'model':model.name, 'allow_partial':args.allow_partial,
                'evaluation_kind':'recorded_action_replay'}
            job['replay_signature'] = stamp
            write(destination/'job.json', job)
            slots = report_root/'_worker_slots'/('gpu_' + str(args.gpu).replace(',', '_'))
            with worker_slot(slots, args.workers, cancelled) as slot:
                env = scene_environment(slots, slot)
                if args.gpu is not None: env['CUDA_VISIBLE_DEVICES'] = args.gpu
                try:
                    run_worker([str(args.runtime_python), '-u', str(Path(__file__).resolve()), '--worker',
                        str(destination/'job.json')], destination, job['settings']['episode_wall_timeout_s'],
                        env=env, process_group=True, cancel_event=cancelled)
                except subprocess.TimeoutExpired:
                    interrupted_result(destination, job['task'], job['settings'], 'ReplayWorkerTimeout')
            if not (destination/'metrics.json').exists():
                interrupted_result(destination, job['task'], job['settings'], 'ReplayWorkerExitedWithoutMetrics')
            result = read(destination/'metrics.json')
        else:
            print('Skipped completed replay:', destination, flush=True)
        return int(not result.get('complete', False)), dict(model=model.name, category=category, instance=episode.name,
            status=result['status'], complete=result.get('complete',False),
            source_episode=str(episode), replay_episode=str(destination))
    for model in models:
        cancelled = threading.Event()
        tasks = [task for task in episodes if task[0] == model]
        print(f'[模型] {model.name}: {len(tasks)} instances; workers={args.workers}; GPU={args.gpu}', flush=True)
        for failed, row in parallel_results(tasks, replay_one, args.workers, cancelled):
            errors += failed
            if row is not None:
                rows.append(row)
                write_csv(report_root/'replay_summary.csv', rows)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
