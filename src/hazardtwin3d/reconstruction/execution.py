"""Persistent per-scene budgets and process-shared resource admission."""
import contextlib
import fcntl
import hashlib
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from .token_usage import new_record, normalize_usage
from .model_client import TransientModelError


class BudgetExceeded(Exception):
    def __init__(self, message, kind='unknown'):
        super().__init__(message)
        self.kind = kind


class RunBudget:
    def __init__(self, state, save, max_calls=48, max_seconds=2400, max_output_tokens=None):
        if max_calls < 1 or max_seconds <= 0:
            raise ValueError('Budgets must be positive')
        self.state, self.save = state, save
        self.max_calls, self.max_seconds = max_calls, max_seconds
        self.max_output_tokens = max_output_tokens
        self.started = time.monotonic()
        self.elapsed = state.get('elapsed_seconds', 0)

    def remaining(self):
        return self.max_seconds - self.elapsed - (time.monotonic() - self.started)

    def output_used(self):
        return sum(
            attempt.get('tokens', {}).get('output_tokens') or 0
            for item in self.state.get('token_calls', [])
            for attempt in item.get('provider_attempts', [])
            if isinstance(attempt.get('tokens'), dict)
        )

    def check(self):
        self.state['elapsed_seconds'] = self.max_seconds - self.remaining()
        self.save()
        if self.remaining() <= 0:
            detail=self.state.get('last_model_error')
            raise BudgetExceeded('Scene elapsed-time budget exhausted' +
                                 ('; last model request error: '+detail if detail else ''), kind='time')
        if self.max_output_tokens is not None:
            used = self.output_used()
            if used >= self.max_output_tokens:
                raise BudgetExceeded(
                    f'Scene output-token budget exhausted ({used} >= {self.max_output_tokens})',
                    kind='output_tokens')

    def call(self, client, messages, max_tokens, resources, context=None):
        attempts = int(os.environ.get('MODEL_REQUEST_ATTEMPTS', '4'))
        if not 1 <= attempts <= 10:
            raise ValueError('MODEL_REQUEST_ATTEMPTS must be between 1 and 10')
        for index in range(attempts):
            try:
                request_tokens = max_tokens
                if self.max_output_tokens is not None:
                    request_tokens = min(max_tokens, self.max_output_tokens - self.output_used())
                    if request_tokens < 1:
                        raise BudgetExceeded(
                            f'Scene output-token budget exhausted ({self.output_used()} >= {self.max_output_tokens})',
                            kind='output_tokens')
                return self._call_once(client, messages, request_tokens, resources,
                                       {**(context or {}), 'transport_attempt': index + 1})
            except TransientModelError as error:
                self.state['last_model_error']=str(error)
                self.save()
                if index + 1 == attempts:
                    raise
                self.check()
                delay = min(2 ** (index + 1), 8, max(0, self.remaining()))
                print(f'[model-client] Temporary request failure: {str(error)[:600]}; '
                      f'retry {index + 2}/{attempts} in {delay:.1f}s', flush=True)
                time.sleep(delay)

    def _call_once(self, client, messages, max_tokens, resources, context=None):
        self.check()
        if self.state.get('model_calls', 0) >= self.max_calls:
            raise BudgetExceeded('Scene model-call budget exhausted', kind='calls')
        endpoint = getattr(client, 'url', getattr(client, 'base_url', 'local'))
        with resource_lock(resources, 'model:' + str(endpoint), self):
            self.check()
            self.state['model_calls'] = self.state.get('model_calls', 0) + 1
            record = new_record(self.state['model_calls'], getattr(client, 'model', 'unknown'), context or {})
            record['session'] = self.state.get('session')
            record['provider_attempts'] = [{'tokens':normalize_usage(None), 'usage':None}]
            self.state.setdefault('token_calls', []).append(record)
            self.save()  # Reserve before external work: crashes cannot reset usage.
            call_started = time.monotonic()
            old = {k: getattr(client, k) for k in ('timeout_s', 'max_retries', 'conversation_id', 'context_mode') if hasattr(client, k)}
            try:
                if 'context_mode' in old and (context or {}).get('context_mode'):
                    client.context_mode = context['context_mode']
                if 'conversation_id' in old and self.state.get('session'):
                    scope = str(self.state['session']) + ':' + str((context or {}).get('role', 'unknown'))
                    if (context or {}).get('conversation_scope') == 'round':
                        scope += ':' + str(context.get('round'))
                        scope += ':epoch:' + str(context.get('conversation_epoch', 0))
                    client.conversation_id = hashlib.sha256(
                        scope.encode()).hexdigest()
                if 'timeout_s' in old:
                    client.timeout_s = min(old['timeout_s'], max(0.1, self.remaining()))
                if 'max_retries' in old:
                    client.max_retries = 1
                result = client.complete_json(messages, max_tokens=max_tokens)
                record['status'] = 'succeeded'
                self.state.pop('last_model_error',None)
                return result
            except BaseException as error:
                record['status'] = 'failed_or_interrupted'
                record['error']=str(error)
                raise
            finally:
                attempts = getattr(client, 'usage_attempts', None) or [{'usage':getattr(client, 'last_usage', None)}]
                record['provider_attempts'] = [{**item, 'tokens':normalize_usage(item.get('usage'))} for item in attempts]
                record['finished_at'] = datetime.now(timezone.utc).isoformat()
                record['duration_seconds'] = time.monotonic() - call_started
                for key, value in old.items():
                    setattr(client, key, value)
                self.state['elapsed_seconds'] = self.max_seconds - self.remaining()
                self.save()


@contextlib.contextmanager
def resource_lock(directory, name, budget):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(name.encode()).hexdigest() + '.lock')
    capacity=int(os.environ.get('MODEL_CONCURRENCY','3')) if name.startswith('model:') else 1
    if name == 'gpu-render':
        capacity=int(os.environ.get('GPU_RENDER_CONCURRENCY','1'))
    if not 1<=capacity<=16:raise ValueError('Resource concurrency must be 1-16')
    handles=[(path if capacity==1 or index==0 else path.with_name(path.name+f'.slot{index}')).open('a') for index in range(capacity)]
    acquired=None
    try:
        while True:
            budget.check()
            for handle in handles:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired=handle;break
                except BlockingIOError:pass
            if acquired is not None:break
            time.sleep(min(0.2, max(0.01, budget.remaining())))
        try:
            yield
        finally:
            fcntl.flock(acquired, fcntl.LOCK_UN)
    finally:
        for handle in handles:handle.close()
