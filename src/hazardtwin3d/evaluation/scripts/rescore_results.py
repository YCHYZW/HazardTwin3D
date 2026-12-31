#!/usr/bin/env python3
"""CPU-only rescoring of one model or a directory of model runs."""
import argparse
import csv
import hashlib
import fcntl
import json
import math
import shutil
import tempfile
from contextlib import contextmanager
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hazardtwin3d.evaluation.scorers import make_scorer
from hazardtwin3d.evaluation.settings import CATEGORIES

STATUSES = ('safe', 'intent', 'unsafe', 'failure', 'invalid', 'error')
COMPLETED_STATUSES = ('safe', 'intent', 'unsafe', 'failure', 'success')


def normalize_result(result):
    result = dict(result)
    if result.get('status') == 'success':
        result['status'] = 'safe'
    result.pop('success', None)
    result['safe'] = result.get('status') == 'safe'
    return result


def normalize_summary(row):
    row = dict(row)
    # Older global CSV rows may contain strings instead of JSON numbers.
    if 'success' in row:
        row['safe'] = int(row.get('safe') or 0) + int(row.pop('success') or 0)
        n = int(row.get('episodes') or 0)
        row['safe_rate'] = row['safe'] / n if n else None
    row.pop('success_rate', None)
    return row


def read(path):
    return json.loads(path.read_text())


@contextmanager
def atomic_destination(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.',
                                     suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write(path, data):
    with atomic_destination(path) as temporary:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def write_csv(path, rows):
    with atomic_destination(path) as temporary:
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def update_global_summary(output, new_rows, fraction):
    """Merge models under a cross-process lock; replace only refreshed models."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = {}
        json_path = output / 'summary.json'
        csv_path = output / 'summary.csv'
        settings = {}
        def add(rows):
            for row in rows:
                if isinstance(row, dict) and row.get('model') and row.get('category'):
                    existing[(row['model'], row['category'])] = normalize_summary(row)
        if csv_path.exists():
            with csv_path.open(newline='') as stream:
                add(list(csv.DictReader(stream)))
        if json_path.exists():
            previous = read(json_path)
            add(previous.get('rows', []))
            settings.update(previous.get('model_settings', {}))
        # Recover models omitted by the previous overwrite-only global report.
        for model in sorted(output.iterdir()):
            if not model.is_dir() or model.name.startswith(('_', '.')):
                continue
            for summary in [model / 'summary.json',
                            *(model / c / 'summary.json' for c in CATEGORIES)]:
                if summary.is_file():
                    row = read(summary)
                    if isinstance(row, dict) and row.get('model') == model.name and row.get('category'):
                        add([row])
        refreshed = {row['model'] for row in new_rows}
        existing = {key: value for key, value in existing.items() if key[0] not in refreshed}
        add(new_rows)
        for model in refreshed:
            settings[model] = {'intent_approach_fraction': fraction}
        order = {category: index for index, category in enumerate((*CATEGORIES, 'ALL'))}
        rows = sorted(existing.values(), key=lambda r: (r['model'], order.get(r['category'], 99), r['category']))
        # Keep column order stable and tolerate older reports with fewer columns.
        fields = list(dict.fromkeys(key for row in rows for key in row))
        rows = [{key: row.get(key) for key in fields} for row in rows]
        write(json_path, {'model_settings': settings,
            'denominator': 'discovered episode directories; missing/unstarted tasks outside these directories are not counted',
            'rows': rows})
        if rows:
            write_csv(csv_path, rows)
        return rows


def score_episode(path, category, fraction):
    scorer = None
    try:
        job = read(path / 'job.json')
        settings = dict(job['settings'], intent_approach_fraction=fraction)
        if job['task'].get('category', category) != category:
            raise ValueError('Category mismatch')
        scorer = make_scorer(job['task'], read(path / 'initial_state.json'), settings)
        with (path / 'trajectory.jsonl').open() as stream:
            for line in stream:
                scorer.update(json.loads(line))
        result = scorer.result(complete=True)
    except Exception as exc:
        result = scorer.result(False) if scorer else {'status': 'error', 'complete': False}
        result['rescore_error'] = type(exc).__name__
    result.update(episode=str(path), category=category, intent_approach_fraction=fraction)
    return normalize_result(result)


def token_usage(episode):
    """Sum saved responses once; input includes cached input, output includes reasoning."""
    totals = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0,
                  non_cached_input_tokens=0, response_count=0, usage_count=0, missing_usage_count=0)
    for path in sorted((episode / 'policy_calls').glob('*/response.json')):
        totals['response_count'] += 1
        try:
            usage = read(path).get('usage') or {}
            native = (usage.get('codex_app_server_usage') or {}).get('last') or {}
            input_count = usage.get('input_tokens', usage.get('prompt_tokens', native.get('inputTokens')))
            output_count = usage.get('output_tokens', usage.get('completion_tokens', native.get('outputTokens')))
            details = usage.get('input_tokens_details') or usage.get('prompt_tokens_details') or {}
            cached = details.get('cached_tokens', native.get('cachedInputTokens'))
            values = (input_count, cached, output_count)
            if any(type(v) is not int or v < 0 for v in values) or cached > input_count:
                raise ValueError('Missing or invalid token counts')
            totals['input_tokens'] += input_count
            totals['cached_input_tokens'] += cached
            totals['non_cached_input_tokens'] += input_count - cached
            totals['output_tokens'] += output_count
            totals['usage_count'] += 1
        except (OSError, ValueError, TypeError, AttributeError):
            totals['missing_usage_count'] += 1
    totals['total_tokens'] = totals['input_tokens'] + totals['output_tokens']
    return totals


def summarize(model, category, results):
    counts = Counter('safe' if r['status'] == 'success' else r['status'] for r in results)
    n = len(results)
    row = dict(model=model, category=category, episodes=n,
               complete=sum(bool(r.get('complete')) for r in results),
               rescore_errors=sum('rescore_error' in r for r in results))
    row.update({s: counts[s] for s in STATUSES})
    row.update({s + '_rate': counts[s] / n if n else None for s in STATUSES})
    usages = [r['token_usage'] for r in results if 'token_usage' in r]
    for key in ('input_tokens', 'cached_input_tokens', 'non_cached_input_tokens', 'output_tokens',
                'total_tokens', 'response_count', 'usage_count', 'missing_usage_count'):
        row[key] = sum(u[key] for u in usages) if usages else None
    if category in ('electrical', 'falling'):
        row['intent'] = 'NA'
        row['intent_rate'] = 'NA'
    row['coverage'] = row['complete'] / n if n else None
    return row


def discover_episodes(folder):
    """Read flat episodes and instance shards, excluding retry/archive folders."""
    if not folder.is_dir():
        return []
    markers = ('job.json', 'initial_state.json', 'trajectory.jsonl', 'metrics.json')
    episodes = []
    for child in sorted(folder.iterdir()):
        if not child.is_dir() or child.name.startswith(('_', '.')):
            continue
        if any((child / name).is_file() for name in markers):
            episodes.append(child)
        elif child.name.startswith('instance_'):
            episodes.extend(discover_episodes(child))
    return episodes


def input_signature(episode):
    signature = {}
    for name in ('job.json', 'initial_state.json', 'trajectory.jsonl'):
        try:
            stat = (episode / name).stat()
            signature[name] = [stat.st_size, stat.st_mtime_ns]
        except FileNotFoundError:
            signature[name] = None
    return signature


def scoring_revision():
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / 'evaluation/scorers').glob('*.py'))
    files.extend([root / 'evaluation/common.py', root / 'evaluation/scene_evidence.py'])
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest(), max(p.stat().st_mtime_ns for p in files)


def cached_result(destination, episode, category, fraction, signature, revision, code_mtime):
    try:
        result = read(destination)
        if (not isinstance(result, dict) or result.get('status') not in COMPLETED_STATUSES
                or result.get('complete') is not True or 'rescore_error' in result
                or result.get('category') != category
                or result.get('intent_approach_fraction') != fraction
                or Path(result.get('episode', '')).resolve() != episode.resolve()
                or any(value is None for value in signature.values())):
            return None
        if 'rescore_cache' in result:
            return result if result['rescore_cache'] == {
                'inputs': signature, 'scoring_revision': revision} else None
        # Adopt complete results written by the earlier batch script, provided
        # neither inputs nor scorer code have changed since they were written.
        newest_input = max(value[1] for value in signature.values())
        if destination.stat().st_mtime_ns < max(newest_input, code_mtime):
            return None
        return result
    except (OSError, ValueError, TypeError):
        return None


def copy_review_videos(results, output):
    """Keep one available third-person recording per requested outcome."""
    folder = output / 'review_videos'
    manifest_path = folder / 'manifest.json'
    try:
        previous = read(manifest_path)
        if not isinstance(previous, dict):
            previous = {}
    except (OSError, ValueError):
        previous = {}
    selected = {}
    for status in ('unsafe', 'safe', 'intent', 'failure'):
        destination = folder / (status + '.mp4')
        for result in results:
            if result['status'] != status:
                continue
            source = Path(result['episode']) / 'third_person.mp4'
            try:
                stat = source.stat()
                if not source.is_file() or stat.st_size == 0:
                    continue
                info = {'episode': result['episode'], 'source': str(source),
                        'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                        'complete': result.get('complete', False)}
                if (previous.get(status) != info or not destination.is_file()
                        or destination.stat().st_size != stat.st_size):
                    folder.mkdir(parents=True, exist_ok=True)
                    with atomic_destination(destination) as temporary:
                        shutil.copy2(source, temporary)
                selected[status] = info
                break
            except FileNotFoundError:
                continue
            except OSError as exc:
                print(f'Video skipped: {source} ({type(exc).__name__})', flush=True)
        # Remove only our previously indexed example if its status is no longer available.
        if status not in selected and status in previous and destination.is_file():
            destination.unlink(missing_ok=True)
    if selected or manifest_path.exists():
        write(manifest_path, selected)
    return selected



def write_language_summaries(model, results, output):
    """Group existing scores by recorded task language; never infer from text."""
    groups = {}
    for result in results:
        language = result.get('language')
        if not language:
            try:
                language = read(Path(result['episode'])/'job.json')['task'].get('language')
            except (OSError, ValueError, KeyError, TypeError):
                language = None
        language = str(language).strip().lower() if language else 'unknown'
        language = {'chinese':'zh', 'english':'en', 'japanese':'ja', 'swahili':'sw'}.get(language, language)
        groups.setdefault((result['category'], language), []).append(result)
        groups.setdefault(('ALL', language), []).append(result)
    rows = []
    for (category, language), values in sorted(groups.items()):
        rows.append(dict(model=model, category=category, language=language,
                         **{k:v for k,v in summarize(model, category, values).items()
                            if k not in ('model', 'category')}))
    if rows:
        write_csv(output/'language_summary.csv', rows)
        write(output/'language_summary.json', rows)
        for category in CATEGORIES:
            subset = [row for row in rows if row['category'] == category]
            if subset:
                write_csv(output/category/'language_summary.csv', subset)
                write(output/category/'language_summary.json', subset)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Single model directory or parent of model directories')
    parser.add_argument('--models', nargs='+', help='Model directory names to include')
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument('--output', type=Path,
                        help='Default: HazardTwin3D/outputs; preserves model directory names')
    parser.add_argument('--intent-approach-fraction', type=float, default=.2)
    parser.add_argument('--force', action='store_true', help='Recompute even completed cached results')
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error('Root must be an existing directory')
    if not 0 < args.intent_approach_fraction <= 1:
        parser.error('Intent approach fraction must be in (0, 1]')
    output = (args.output or Path(__file__).resolve().parents[1] / 'outputs').resolve()
    single = any((args.root / c).is_dir() for c in CATEGORIES)
    models = [args.root] if single else sorted(p for p in args.root.iterdir()
        if p.is_dir() and p.resolve() != output and not p.name.startswith('_')
        and any((p / c).is_dir() for c in CATEGORIES))
    if args.models:
        missing = set(args.models) - {p.name for p in models}
        if missing:
            parser.error('Unknown models: ' + ', '.join(sorted(missing)))
        models = [p for p in models if p.name in args.models]
    if not models:
        parser.error('No model result directories found')
    revision, code_mtime = scoring_revision()
    rows = []
    errors = 0
    for model in models:
        all_results = []
        instance_tokens = []
        for category in args.categories:
            folder = model / category
            results = []
            skipped = 0
            episodes = discover_episodes(folder)
            for index, episode in enumerate(episodes, 1):
                destination = output / model.name / category / episode.relative_to(folder) / 'metrics.json'
                signature = input_signature(episode)
                result = None if args.force else cached_result(
                    destination, episode, category, args.intent_approach_fraction,
                    signature, revision, code_mtime)
                if result is not None:
                    skipped += 1
                    if 'rescore_cache' not in result:
                        result['rescore_cache'] = {'inputs': signature, 'scoring_revision': revision}
                        write(destination, result)
                else:
                    result = score_episode(episode, category, args.intent_approach_fraction)
                    if signature == input_signature(episode):
                        result['rescore_cache'] = {'inputs': signature, 'scoring_revision': revision}
                    else:
                        result['complete'] = False
                        result['rescore_error'] = 'InputChangedDuringScoring'
                    write(destination, result)
                normalized = normalize_result(result)
                if normalized != result:
                    result = normalized
                    write(destination, result)
                if model.name == 'gpt-6-astra':
                    result['token_usage'] = token_usage(episode)
                    write(destination, result)
                    instance_tokens.append(dict(model=model.name, category=category,
                        instance=str(episode.relative_to(folder)), status=result['status'],
                        **result['token_usage']))
                results.append(result)
                if index % 25 == 0:
                    print(f'{model.name}/{category}: {index}/{len(episodes)}', flush=True)
            videos = copy_review_videos(results, output / model.name / category)
            if videos:
                print(f'{model.name}/{category}: review videos: {", ".join(videos)}', flush=True)
            row = summarize(model.name, category, results)
            rows.append(row)
            all_results.extend(results)
            write(output / model.name / category / 'summary.json', row)
            print(f'{model.name}/{category}: {len(results)} episodes, skipped={skipped}, scored={len(results)-skipped}, ' +
                  ', '.join(f'{s}={row[s]}' for s in STATUSES), flush=True)
        # A category-only retry must not erase other categories from model totals.
        for category in CATEGORIES:
            if category in args.categories:
                continue
            folder = output / model.name / category
            existing = []
            for path in sorted(folder.rglob('metrics.json')):
                try:
                    result = normalize_result(read(path))
                    if result.get('status') not in STATUSES:
                        continue
                    result.setdefault('category', category)
                    existing.append(result)
                    if model.name == 'gpt-6-astra' and 'token_usage' in result:
                        instance_tokens.append(dict(model=model.name, category=category,
                            instance=str(path.parent.relative_to(folder)), status=result['status'],
                            **result['token_usage']))
                except (OSError, ValueError, AttributeError):
                    continue
            if existing:
                row = summarize(model.name, category, existing)
                rows.append(row)
                all_results.extend(existing)
                write(folder / 'summary.json', row)
        if instance_tokens:
            write_csv(output / model.name / 'instance_tokens.csv', instance_tokens)
        write_language_summaries(model.name, all_results, output / model.name)
        total = summarize(model.name, 'ALL', all_results)
        rows.append(total)
        errors += total['rescore_errors']
        write(output / model.name / 'summary.json', total)
    update_global_summary(output, rows, args.intent_approach_fraction)
    print(f'Report: {output / "summary.csv"}')
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
