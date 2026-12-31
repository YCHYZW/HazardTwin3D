"""Append request changes without duplicating the active conversation's prefix."""
import hashlib
import json

INSTRUCTIONS = (
    'Maintain the active request as indexed message slots. Each update REPLACES the old '
    'message at that index; retain slots not updated, and discard slots at or above '
    'active_message_count. Only this reconstructed active request is authoritative: '
    'earlier replies and replaced candidates/evidence are history, not current state. '
    'Respect system/developer roles before user roles. Images are identified by sha256; '
    'reuse a previously supplied image only when its sha256 matches exactly. '
    'Return only the answer requested by the active messages. Do not use tools.\n'
)


def content_hash(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def conversation_inputs(payload, images, previous=None):
    messages, attachments = [], []
    for message in payload['messages']:
        parts = message['content']
        if isinstance(parts, str):
            parts = [{'type': 'text', 'text': parts}]
        normalized = []
        for part in parts:
            if part['type'] == 'text':
                normalized.append({'type': 'text', 'text': part['text']})
            else:
                digest = hashlib.sha256(part['image_url']['url'].encode()).hexdigest()
                path = images[len(attachments)]
                attachments.append((digest, path))
                normalized.append({'type': 'image', 'sha256': digest})
        messages.append({'role': message['role'], 'content': normalized})
    old = previous.get('messages', []) if previous else []
    hashes = [content_hash(m) for m in messages]
    old_hashes = previous.get('message_hashes', [content_hash(m) for m in old]) if previous else []
    updates = [{'index': i, **m} for i, m in enumerate(messages) if i >= len(old_hashes) or hashes[i] != old_hashes[i]]
    reply_hash = (previous.get('reply_hash') or (content_hash(previous['reply']) if 'reply' in previous else None)) if previous else None
    if reply_hash is not None:
        # The preceding model answer is already in the server's thread history.
        # The framework also includes it in the portable HTTP request so retries
        # can recover on a fresh worker; avoid sending its full JSON twice here.
        for update in updates:
            if update['role'] != 'assistant' or any(p['type'] != 'text' for p in update['content']):
                continue
            text = ''.join(p['text'] for p in update['content'])
            identical = content_hash(text) == reply_hash
            if identical:
                update['content'] = [{'type':'text', 'text':'Use the immediately preceding assistant answer already in this thread as this diagnostic message; do not replay its changes.'}]
    previous_images = set(previous.get('images', [])) if previous else set()
    text = (INSTRUCTIONS if previous is None else 'Update the active request; replaced messages supersede all earlier versions.\n')
    text += json.dumps({'active_message_count': len(messages), 'message_updates': updates,
                        'response_format': payload.get('response_format', {'type': 'text'})}, ensure_ascii=False)
    inputs = [{'type': 'text', 'text': text}]
    current_images = set()
    for digest, path in attachments:
        if digest not in previous_images and digest not in current_images:
            inputs.extend([{'type': 'text', 'text': 'Image sha256=' + digest},
                           {'type': 'localImage', 'path': str(path)}])
        current_images.add(digest)
    state = {'messages': messages, 'message_hashes': hashes, 'images': sorted(previous_images | current_images)}
    return inputs, state


def estimate_conversation(messages, previous=None):
    """Estimate exactly the same serialized delta and image set as the proxy."""
    import math
    image_count = sum(part.get('type') == 'image_url' for message in messages
                      for part in (message['content'] if isinstance(message['content'], list) else []))
    inputs, state = conversation_inputs({'messages': messages, 'response_format': {'type': 'json_object'}},
                                       [None] * image_count, previous)
    tokens = 256 + sum(8192 if part['type'] == 'localImage' else
                       math.ceil(len(part['text'].encode()) / 2) + 32 for part in inputs)
    # Checkpoints need hashes, not another copy of all candidate text.
    state.pop('messages')
    return tokens, state
