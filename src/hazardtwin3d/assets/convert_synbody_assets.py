#!/usr/bin/env python3
"""Convert SynBody FBX in isolated Blender workers; no Isaac Sim required.

Start with --subject 0000001. Use --all --resume for the full pack.
The worker evaluates the supplied FBX rig, so SMPL-X model files are not needed.
Use --hair-mode short with explicit subjects to add replacement short hair when
the source FBX lacks hair. This does not reconstruct the original hairstyle.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from hazardtwin3d.assets._synbody_usd import VERSION

DEFAULT_SOURCE = os.environ.get('SYNBODY_SOURCE_PATH', str(Path.cwd() / 'assets/synbody_fbx'))
DEFAULT_OUTPUT = os.environ.get('SYNBODY_ASSETS_PATH', str(Path.cwd() / 'assets/synbody_usd'))
SHORT_HAIR_REVISION = 2


def conversion_options(hair_mode='source'):
    options = {'hair_mode': hair_mode}
    if hair_mode == 'short':
        options['short_hair_revision'] = SHORT_HAIR_REVISION
    return options


def requested_options(directory, hair_mode=None, resume=False):
    # Ordinary --all --resume must not undo an explicitly supplemented subject.
    # An explicit --hair-mode source can still restore the source appearance.
    if hair_mode is None and resume:
        try:
            record = json.loads((directory / 'metadata.json').read_text())
            saved = record.get('conversion_options', {}).get('hair_mode', 'source')
            if saved in {'source', 'short'}:
                hair_mode = saved
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    return conversion_options(hair_mode or 'source')


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def completed(directory, source, options=None):
    try:
        record = json.loads((directory / 'metadata.json').read_text())
        fingerprint = {'size': source.stat().st_size, 'mtime_ns': source.stat().st_mtime_ns}
        if record['version'] != VERSION or record['source_fingerprint'] != fingerprint:
            return None
        # Older v2 files faithfully preserve the FBX and have no options record.
        # Resume must rebuild when a requested appearance policy changes, while
        # publishing/indexing can still accept a mix of source and repaired hair.
        if options is not None and record.get('conversion_options', conversion_options()) != options:
            return None
        if {v['kind'] for v in record['variants']} != {'body', 'left_hand', 'right_hand'}:
            return None
        paths = [v[key] for v in record['variants'] for key in ('usd_path', 'surface_path')]
        paths += record['texture_files']
        if not all((directory / name).is_file() and (directory / name).stat().st_size for name in paths):
            return None
        return record
    except (OSError, ValueError, KeyError, TypeError):
        return None


def publish_manifest(root, failures):
    records = []
    for path in sorted(root.glob('*/metadata.json')):
        try:
            record = json.loads(path.read_text())
            source = Path(record['source_fbx'])
            if source.is_file() and completed(path.parent, source):
                records.append(record)
        except (OSError, ValueError, KeyError):
            continue
    atomic_json(root / 'manifest.json', dict(version=VERSION, source='SynBody',
        subjects=records, failures=failures, runtime_verified=False,
        license='CC-BY-NC-SA-4.0; retain SynBody attribution and applicable SMPL-X terms'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', default=DEFAULT_SOURCE)
    parser.add_argument('--output-root', default=DEFAULT_OUTPUT)
    parser.add_argument('--subject', action='append', help='Repeat to select subjects, e.g. 0000001')
    parser.add_argument('--all', action='store_true', help='Explicitly convert all downloaded subjects')
    parser.add_argument('--blender', default=os.environ.get('BLENDER_BIN', 'blender'))
    parser.add_argument('--bpy-python', help='Alternative Python interpreter with bpy and numpy installed')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--hair-mode', choices=('source', 'short'),
                        help='Preserve source appearance, or add short hair to explicit subjects; defaults to source for new assets and the saved mode on resume')
    parser.add_argument('--asset-timeout', type=float, default=600)
    parser.add_argument('--inspect', action='store_true', help='List inputs without starting Blender')
    args = parser.parse_args()
    if args.hair_mode == 'short' and (not args.subject or args.all):
        parser.error('--hair-mode short requires explicit --subject IDs without --all; inspect hats/existing hair first')
    source = Path(args.source_root).expanduser().resolve()
    files = sorted(source.glob('*/SMPL-XL-baked.fbx'))
    if args.subject:
        files = [p for p in files if p.parent.name in args.subject]
        missing = set(args.subject) - {p.parent.name for p in files}
        if missing:
            parser.error('Missing subjects: ' + ', '.join(sorted(missing)))
    elif not args.all:
        files = files[:1]
    if not files:
        parser.error('No */SMPL-XL-baked.fbx files found')
    if args.asset_timeout <= 0:
        parser.error('--asset-timeout must be positive')
    if args.inspect:
        print(json.dumps([dict(subject=p.parent.name, fbx=str(p), bytes=p.stat().st_size,
                               metadata=(p.parent/'meta_smplx.npz').is_file()) for p in files], indent=2))
        return 0
    executable = shutil.which(args.bpy_python or args.blender)
    if not executable:
        parser.error('Blender not found. Set --blender /path/to/blender or --bpy-python /path/to/python-with-bpy')
    output = Path(args.output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent workers from publishing over one another.
    import fcntl
    with (output / 'conversion.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another converter owns this output directory')
        failures = []
        succeeded = existing = 0
        started = time.monotonic()
        worker = Path(__file__).with_name('synbody_blender_worker.py')
        for index, fbx in enumerate(files, 1):
            subject = fbx.parent.name
            final = output / subject
            options = requested_options(final, args.hair_mode, args.resume)
            if args.resume and completed(final, fbx, options):
                existing += 1
                print(f'[{index}/{len(files)}] {subject}: existing', flush=True)
                continue
            temp = Path(tempfile.mkdtemp(prefix=f'.{subject}_', dir=output))
            log_path = output / f'{subject}.log'
            args_path = temp / 'request.json'
            atomic_json(args_path, dict(source=str(fbx), output=str(temp), conversion_options=options))
            command = ([executable, str(worker), '--request', str(args_path)] if args.bpy_python else
                       [executable, '--background', '--factory-startup', '--python-exit-code', '1',
                        '--python', str(worker), '--', '--request', str(args_path)])
            print(f'[{index}/{len(files)}] {subject}: importing/posing/exporting; log={log_path}', flush=True)
            try:
                with log_path.open('w') as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    deadline = time.monotonic() + args.asset_timeout
                    while True:
                        try:
                            code = process.wait(timeout=min(10, max(.1, deadline-time.monotonic())))
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                process.terminate()
                                try:
                                    process.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    process.kill(); process.wait()
                                raise TimeoutError(f'Asset exceeded {args.asset_timeout:g}s; see {log_path}')
                            status = temp / 'stage.txt'
                            print('  ' + (status.read_text().strip() if status.exists() else 'starting Blender'), flush=True)
                    if code:
                        raise RuntimeError(f'Blender worker exited {code}; see {log_path}')
                if not completed(temp, fbx, options):
                    raise RuntimeError(f'Incomplete asset output; see {log_path}')
                if final.exists():
                    # Preserve a previous conversion until replacement is ready.
                    backup = output / ('.' + subject + '_previous')
                    if backup.exists():
                        shutil.rmtree(backup)
                    final.replace(backup)
                    try:
                        temp.replace(final)
                    except BaseException:
                        backup.replace(final)
                        raise
                    shutil.rmtree(backup)
                else:
                    temp.replace(final)
                succeeded += 1
                print(f'  converted; elapsed={time.monotonic()-started:.0f}s', flush=True)
            except KeyboardInterrupt:
                if 'process' in locals() and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                raise
            except Exception as error:
                failures.append(dict(subject=subject, error=str(error)))
                print('  failed: ' + str(error), flush=True)
            finally:
                if temp.exists():
                    shutil.rmtree(temp)
                publish_manifest(output, failures)
        print(f'Finished: converted={succeeded} existing={existing} failed={len(failures)}; {output}/manifest.json')
        return 2 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
