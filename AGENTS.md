# HazardTwin3D development constraints

The user explicitly requires preservation of the original dual-agent generation engine.

- Do not replace, simplify, delete or rewrite its generation/auditing roles, prompts,
  patch handling, revision loop, evidence checks, memory, budgets, resume or stop logic.
- The source baseline is digital-cousins. `engine_source_manifest.json` records the
  original and relocated hashes. Listed core files differ only by import namespaces.
- Put package configuration, asset paths, user prompt additions and acceptance-rule
  integration in `integrations/`, `config.py`, `jobs.py` and the CLI boundary.
- Do not update hashes merely to make a changed engine pass its integrity test.
  Changing the generation algorithm requires an explicit new user instruction.
- Preserve original engine artifacts and distinguish static compilation from an
  independently audited reconstruction. Never substitute another generation path.
- Run the source-integrity and real-scheduler fixture tests before committing.
- No PyPI upload, website publication or Git push without an explicit user request.
