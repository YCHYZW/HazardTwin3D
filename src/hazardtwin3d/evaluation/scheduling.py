"""Shared bounded scene concurrency across models and category evaluators."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import threading

DEFAULT_PARALLEL_TASKS = 3


def dispatch_stop_requested(launch_path):
    """Optional per-launch drain: finish active episodes and leave pending IDs intact."""
    launch_path = Path(launch_path)
    if not launch_path.is_file():
        return False
    return json.loads(launch_path.read_text()).get('dispatch_control', {}).get('stop_after_current_episode') is True


class WorkerCancelled(Exception):
    pass


def normalize_category_arguments(argv):
    """Accept --category water fire as an alias for --categories water fire."""
    result = list(argv)
    for i, arg in enumerate(result):
        if arg == '--category':
            end = i + 1
            while end < len(result) and not result[end].startswith('-'):
                end += 1
            if end - i - 1 > 1:
                result[i] = '--categories'
    return result


def category_child_arguments(argv, category):
    """Replace a category group without losing other explicitly selected options."""
    result = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ('--category', '--categories') or arg.startswith(('--category=', '--categories=')):
            i += 1
            while i < len(argv) and not argv[i].startswith('-'):
                i += 1
        else:
            result.append(arg)
            i += 1
    return [*result, '--category', category]


def shared_worker_environment(env, directory, capacity=DEFAULT_PARALLEL_TASKS):
    return {**env, 'ROBOSHACKLES_WORKER_SLOTS': str(Path(directory).resolve()),
            'ROBOSHACKLES_MAX_WORKERS': str(capacity)}


@contextmanager
def worker_slot(directory, capacity, cancelled):
    """OS locks release on exit/crash; every category shares the same slot set."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    while not cancelled.is_set():
        for slot in range(capacity):
            stream = (directory / f'slot_{slot}.lock').open('a')
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                continue
            try:
                if cancelled.is_set():
                    raise WorkerCancelled()
                yield slot
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)
                stream.close()
            return
        cancelled.wait(.1)
    raise WorkerCancelled()


def scene_environment(directory, slot):
    """Isolate native renderer/compiler caches per concurrently executing slot."""
    env = dict(os.environ)
    root = Path(directory) / 'runtime' / f'slot_{slot}'
    for key, name in [('OMNIGIBSON_APPDATA_PATH', 'appdata'),
                      ('TORCHINDUCTOR_CACHE_DIR', 'torchinductor'), ('TRITON_CACHE_DIR', 'triton')]:
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env


def parallel_results(tasks, run, capacity, cancelled):
    """Yield completed results on the coordinator thread; stop workers on Ctrl+C/TERM."""
    executor = ThreadPoolExecutor(max_workers=capacity, thread_name_prefix='scene')
    main_thread = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGTERM) if main_thread else None
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    if main_thread:
        signal.signal(signal.SIGTERM, interrupt)
    futures = []
    try:
        futures = [executor.submit(run, task) for task in tasks]
        for future in as_completed(futures):
            yield future.result()
    finally:
        cancelled.set()
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        if main_thread:
            signal.signal(signal.SIGTERM, previous)
