import base64
import json
import mimetypes
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import requests


JSON_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class TransientModelError(RuntimeError):
    """A connection failure or temporary upstream HTTP failure."""


class IncompleteModelResponse(ValueError):
    """The provider stopped before producing a complete final response."""


def load_api_key_file(path, variable="DEEPSEEK_API_KEY"):
    """Read a raw key or KEY=value file without placing the secret in config JSON."""
    path = Path(path)
    if not path.is_file():
        return None
    values = {}
    raw_values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip().strip("\"'")
        else:
            raw_values.append(line.strip("\"'"))
    key = values.get(variable)
    if key:
        return key
    if len(raw_values) == 1:
        return raw_values[0]
    raise ValueError(f"{path} does not contain {variable}=... or one raw key")


def _first_json_start(text):
    for index, char in enumerate(text):
        if char == '{' or char == '[':
            return index
    return None


def _balanced_json_end(text, start):
    """Index of the closing delimiter for the JSON value at @start, or None if unbalanced."""
    stack = []
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == '{':
            stack.append('}')
        elif char == '[':
            stack.append(']')
        elif char == '}' or char == ']':
            if not stack or char != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return index
    return None


def _repair_truncated_json(text):
    """Close unterminated strings/brackets/braces so a truncated JSON value can be parsed."""
    if '{' not in text and '[' not in text:
        return None
    repaired = []
    stack = []
    in_string = False
    escaped = False
    for char in text:
        repaired.append(char)
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == '{':
            stack.append('}')
        elif char == '[':
            stack.append(']')
        elif char == '}' or char == ']':
            if stack and stack[-1] == char:
                stack.pop()
    if in_string:
        repaired.append('"')
    while stack:
        repaired.append(stack.pop())
    return ''.join(repaired)


def parse_json_response(text):
    """Parse a model reply into JSON, tolerating fences, trailing prose and truncation."""
    if not isinstance(text, str):
        raise ValueError("model response must be text")
    match = JSON_FENCE.match(text)
    if match:
        text = match.group(1)
    candidates = [text]
    start = _first_json_start(text)
    if start is not None:
        end = _balanced_json_end(text, start)
        if end is not None:
            candidates.append(text[start:end + 1])
    repaired = _repair_truncated_json(text)
    if repaired is not None and repaired != text:
        candidates.append(repaired)
    last_error = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError) as error:
            last_error = error
    raise ValueError(f"model did not return one valid JSON object: {last_error}") from last_error


def image_data_url(path):
    path = Path(path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


class OpenAICompatibleClient:
    """Small client usable with separate VLM and planner endpoints."""

    def __init__(self, base_url, api_key, model, timeout_s=120, max_retries=3,
                 reasoning_effort=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort
        if model.startswith('deepseek-') and reasoning_effort:
            self.reasoning_effort = {'medium':'high', 'xhigh':'high'}.get(reasoning_effort, reasoning_effort)
            if self.reasoning_effort not in ('low', 'high', 'max'):
                raise ValueError('DeepSeek reasoning effort must be low, high or max')
        self.last_response_text = None
        self.last_finish_reason = None
        # Distinct generator/auditor clients keep distinct local proxy histories.
        self.conversation_id = uuid.uuid4().hex
        self.context_mode = 'conversation'

    def complete_json(self, messages, max_tokens=4096):
        self.last_usage = None
        self.last_proxy_metadata = None
        self.usage_attempts = []
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        # Preserve legacy non-thinking clients; explicit effort enables thinking.
        if self.model.startswith("deepseek-"):
            payload["thinking"] = {"type": "enabled" if self.reasoning_effort else "disabled"}
            if self.reasoning_effort:
                payload.pop('temperature', None)
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if urlsplit(self.url).hostname in ('127.0.0.1', 'localhost', '::1'):
            headers['X-Codex-Context-Mode'] = self.context_mode
            if self.context_mode == 'conversation':
                headers['X-Codex-Conversation-ID'] = self.conversation_id
        last_error = None
        attempt = 0
        busy_deadline = time.monotonic() + self.timeout_s
        busy_logged = False
        while attempt < self.max_retries:
            try:
                remaining = busy_deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f'Local Codex proxy remained busy or request deadline exhausted after {self.timeout_s}s at {self.url}')
                response = requests.post(self.url, headers=headers, json=payload, timeout=min(self.timeout_s, remaining))
                if response.status_code == 429:
                    try:
                        message = response.json().get('error', {}).get('message', '')
                    except (ValueError, AttributeError):
                        message = ''
                    if message.startswith('Codex is busy'):
                        if not busy_logged:
                            print(f'[model-client] Local proxy busy; waiting for a free slot (up to {self.timeout_s}s)', flush=True)
                            busy_logged = True
                        remaining = busy_deadline - time.monotonic()
                        if remaining <= 0:
                            raise RuntimeError(f'Local Codex proxy remained busy for {self.timeout_s}s at {self.url}')
                        try:
                            delay = max(1, min(30, float(response.headers.get('Retry-After', '5'))))
                        except (TypeError, ValueError):
                            delay = 5
                        response.close()
                        time.sleep(min(delay, remaining))
                        continue
                    # Treat provider rate limiting as transient so the shared
                    # RunBudget backoff can retry it without spending a scene
                    # repair round on a non-scene failure.
                    response.close()
                    raise TransientModelError(
                        f'model provider rate limited request (HTTP 429) at {self.url}')
                if response.status_code >= 400:
                    try:
                        error_body = response.json()
                        self.last_usage = error_body.get("usage") if isinstance(error_body, dict) else None
                    except ValueError:
                        self.last_usage = None
                    self.usage_attempts.append({"http_status":response.status_code, "usage":self.last_usage})
                if 400 <= response.status_code < 500 and response.status_code not in (408, 429):
                    detail = response.text
                    if self.api_key:
                        detail = detail.replace(self.api_key, "[REDACTED]")
                    raise RuntimeError(
                        f"model {self.model!r} request rejected (HTTP {response.status_code}) "
                        f"at {self.url}: {detail[:2000]}"
                    )
                if response.status_code >= 400:
                    response.raise_for_status()
                body = response.json()
                self.last_usage = body.get("usage") if isinstance(body, dict) else None
                self.last_proxy_metadata = body.get('proxy_metadata') if isinstance(body, dict) else None
                self.usage_attempts.append({"http_status":response.status_code, "usage":self.last_usage,
                                           **({'proxy_metadata': self.last_proxy_metadata} if self.last_proxy_metadata else {})})
                response.raise_for_status()
                choice = body["choices"][0]
                self.last_finish_reason = choice.get('finish_reason')
                if self.last_finish_reason == 'length':
                    raise IncompleteModelResponse(
                        'model output truncated: finish_reason=length; retry with a complete JSON response')
                message = choice["message"]
                content = message.get("content")
                reasoning = message.get("reasoning_content")
                last_error = None
                for candidate in (content, reasoning):
                    if not isinstance(candidate, str) or not candidate.strip():
                        continue
                    self.last_response_text = candidate
                    try:
                        return parse_json_response(candidate)
                    except ValueError as error:
                        last_error = error
                raise ValueError(f"model returned no valid JSON in content or reasoning_content: {last_error or 'both were empty'}")
            except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2 ** attempt, 4))
                attempt += 1
        temporary = isinstance(last_error, (requests.ConnectionError, requests.Timeout))
        if isinstance(last_error, requests.HTTPError) and last_error.response is not None:
            temporary = last_error.response.status_code in (408, 500, 502, 503, 504)
        error_type = TransientModelError if temporary else RuntimeError
        raise error_type(f"model request failed after {self.max_retries} attempts: {last_error}") from last_error
