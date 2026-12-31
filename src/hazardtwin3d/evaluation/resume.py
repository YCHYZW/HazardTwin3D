"""Shared continuation and migration of older timestamped evaluation runs."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re

from hazardtwin3d.evaluation.common import load


def active_evaluators(output):
    """Find evaluator processes writing within this category's result directory."""
    output = Path(output).resolve()
    active = []
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal() or int(process.name) == os.getpid():
            continue
        try:
            args = process.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0')
            if not (any(Path(arg).name == 'evaluate.py' for arg in args)
                    or any(args[i:i+2] == ['-m', 'hazardtwin3d.evaluation'] for i in range(len(args)-1))):
                continue
            for flag in ('--output', '--worker'):
                if flag in args:
                    path = Path(args[args.index(flag)+1]).resolve()
                    if path == output or output in path.parents:
                        active.append(int(process.name))
                        break
        except (OSError, ValueError, IndexError):
            continue
    return active


def migrate_legacy_runs(output, tasks, names, policy, settings):
    """Bring matching old results into the stable category directory, preserving artifacts."""
    from hazardtwin3d.evaluation.runner import completed_task_result
    output = Path(output)
    legacy_runs = [path for path in output.iterdir() if path.is_dir()
                   and re.fullmatch(r'\d{8}T\d{6}(?:_\d+)?Z', path.name)]
    archive = output / '_attempts'
    if archive.is_dir():
        legacy_runs.extend(path for path in archive.iterdir()
                           if path.is_dir() and path.name.startswith('legacy_'))
    legacy_runs.sort(key=lambda path: path.name.removeprefix('legacy_'), reverse=True)
    migrated = []
    for legacy in legacy_runs:
        try:
            config = load(legacy / 'run_config.json')
        except (OSError, ValueError):
            continue
        previous = config.get('policy', {})
        if any(previous.get(key, 'native' if key == 'control_mode' else None)
               != policy.get(key, 'native' if key == 'control_mode' else None)
               for key in ('model', 'backend', 'control_mode')):
            continue
        archive = output / '_attempts'
        archive.mkdir(exist_ok=True)
        for task in tasks:
            stored_name = config.get('task_output_directories', {}).get(task['task_id'])
            candidates = (stored_name, task['task_id'], task.get('scene_id'), task.get('case_id'))
            source = next((legacy / name for name in candidates
                           if isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-]+', name)
                           and (legacy / name).is_dir()), None)
            if source is None:
                continue
            target = output / names[task['task_id']]
            if target.exists():
                if completed_task_result(target, task, settings) is not None:
                    continue
                if completed_task_result(source, task, settings) is None:
                    continue
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                target.rename(archive / (target.name + '_' + stamp))
            source.rename(target)
            migrated.append(task['task_id'])
        if legacy.parent == output:
            destination = archive / ('legacy_' + legacy.name)
            if destination.exists():
                destination = archive / ('legacy_' + legacy.name + '_' +
                                         datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
            legacy.rename(destination)
    return migrated
