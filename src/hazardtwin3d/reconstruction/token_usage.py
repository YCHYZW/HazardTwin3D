"""Provider-reported accounting. Missing measurements stay unknown."""
from datetime import datetime, timezone


def count(value):
    return value if type(value) is int and value >= 0 else None


def normalize_usage(raw):
    raw = raw if isinstance(raw, dict) else {}
    incoming = count(raw.get('prompt_tokens', raw.get('input_tokens')))
    outgoing = count(raw.get('completion_tokens', raw.get('output_tokens')))
    details = raw.get('prompt_tokens_details') or raw.get('input_tokens_details') or {}
    cached = count(details.get('cached_tokens')) if isinstance(details, dict) else None
    if cached is None:
        cached = count(raw.get('cached_input_tokens', raw.get('prompt_cache_hit_tokens')))
    cache_write = count(raw.get('cache_creation_input_tokens', raw.get('cache_write_tokens')))
    total = count(raw.get('total_tokens'))
    if total is None and incoming is not None and outgoing is not None:
        total = incoming + outgoing
    return {'input_tokens': incoming, 'output_tokens': outgoing, 'cached_input_tokens': cached,
            'uncached_input_tokens': incoming-cached if incoming is not None and cached is not None and cached <= incoming else None,
            'cache_write_tokens': cache_write, 'total_tokens': total}


def summarize(records, include_groups=True):
    measurements = [attempt['tokens'] for record in records for attempt in record.get('provider_attempts', [])]
    totals, coverage = {}, {}
    for key in normalize_usage(None):
        values = [item[key] for item in measurements if item.get(key) is not None]
        totals[key] = sum(values) if values else None
        coverage[key] = {'reported_attempts':len(values), 'unknown_attempts':len(measurements)-len(values)}
    result = {'model_calls':len(records), 'totals':totals, 'coverage':coverage,
              'cache_note':'Cached input is part of input_tokens; do not add it again. Null means unreported, not zero.'}
    if include_groups:
        for field in ('role', 'stage', 'model'):
            groups = {}
            for record in records:
                groups.setdefault(record.get(field) or 'unknown', []).append(record)
            result['by_' + field] = {key:summarize(items, include_groups=False) for key,items in groups.items()}
    return result


def new_record(call_id, model, context):
    return {'call_id':call_id, 'model':model, **context, 'status':'started',
            'started_at':datetime.now(timezone.utc).isoformat(), 'provider_attempts':[]}


def write_csv(path, records):
    import csv
    import os
    import tempfile
    from pathlib import Path
    path = Path(path)
    fields = ['session','call_id','role','stage','round','attempt','model','status','started_at','finished_at',
              'duration_seconds','provider_attempt','http_status',*normalize_usage(None)]
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as handle:
            temporary = handle.name
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in records:
                for index, attempt in enumerate(record.get('provider_attempts', []), 1):
                    row = {key:record.get(key) for key in fields}
                    row.update(provider_attempt=index, http_status=attempt.get('http_status'), **attempt['tokens'])
                    writer.writerow(row)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
