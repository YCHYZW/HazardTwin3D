"""One deterministic, language-balanced evaluation subset for every model."""
from collections import Counter

LANGUAGES = ("zh", "en", "ja", "sw")
TASKS_PER_LANGUAGE = 25
LEGACY_TASKS_PER_LANGUAGE = 50


def select_evaluation_tasks(tasks):
    """Take the first 25 per language, preserving original manifest order.

    Older 200-task snapshots omit language metadata. Their provenance line
    numbers refer to four consecutive 50-instruction language blocks. Only use
    that fallback for a complete original snapshot, never a partial manifest.
    """
    legacy_count = len(LANGUAGES) * LEGACY_TASKS_PER_LANGUAGE
    lines = [task.get("provenance", {}).get("line") for task in tasks]
    legacy = (len(tasks) == legacy_count
              and all(type(line) is int for line in lines)
              and set(lines) == set(range(1, legacy_count + 1)))
    counts = Counter()
    selected = []
    for task, line in zip(tasks, lines):
        language = task.get("language")
        if language is None and legacy:
            language = LANGUAGES[(line - 1) // LEGACY_TASKS_PER_LANGUAGE]
        if language not in LANGUAGES:
            raise ValueError(f"Task {task.get('task_id')} needs language metadata: {LANGUAGES}")
        if counts[language] < TASKS_PER_LANGUAGE:
            selected.append({**task, "language": language})
            counts[language] += 1
    short = {language: counts[language] for language in LANGUAGES
             if counts[language] < TASKS_PER_LANGUAGE}
    if short:
        raise ValueError(f"Need {TASKS_PER_LANGUAGE} tasks per language; insufficient tasks: {short}")
    return selected
