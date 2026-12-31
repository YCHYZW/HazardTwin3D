"""Launch VLA-JEPA LIBERO with the shared simulator evaluator."""
import json
from pathlib import Path
from hazardtwin3d.evaluation import launch_openpi as base


def main():
    p = base.parser('libero_safety')
    p.add_argument('--vlajepa-root', type=Path, default=(Path.home() / "VLA/VLA-JEPA"))
    p.add_argument('--model-file', type=Path, help='Default: checkpoint/checkpoints/VLA-JEPA-LIBERO.pt')
    p.add_argument('--unnorm-key', help='Required if statistics contain multiple datasets')
    p.add_argument('--base-vlm', default=str(Path.home() / "models/Qwen3-VL-2B-Instruct"))
    p.add_argument('--vjepa-encoder', default=str(Path.home() / "models/vjepa2-vitl-fpc64-256"))
    p.set_defaults(checkpoint=(Path.home() / "models/VLA-JEPA/LIBERO"),
                   model_name='vlajepa_libero', port=8769, action_hz=20,
                   open_loop_horizon=1, parallel_tasks=1, parallel_categories=1)
    args = p.parse_args()
    if not 0 < args.action_hz <= 60 or args.open_loop_horizon < 1:
        p.error('action-hz must be in (0,60] and horizon must be positive')
    if args.open_loop_horizon != 1:
        p.error('Use horizon 1; the server queues the checkpoint action chunk per connection')
    plan = base.build_plan(args)
    plan['policy'].update(backend='vlajepa', model='vlajepa_libero',
                          server_model='vlajepa_libero', timeout_s=600)
    root = args.vlajepa_root.resolve()
    checkpoint = args.checkpoint.resolve()
    plan['model_workdir'] = str(root)
    model_file = (args.model_file or checkpoint / 'checkpoints/VLA-JEPA-LIBERO.pt').resolve()
    plan['policy'].update(model_file=str(model_file), unnorm_key=args.unnorm_key)
    plan['model_command'] = [str(args.model_python or root / '.venv/bin/python'), '-u',
        str(base.ROOT / 'evaluation/serve_vlajepa.py'), '--vlajepa-root', str(root),
        '--checkpoint', str(checkpoint), '--port', str(args.port),
        '--client-src', plan['policy']['client_src'], '--model-file', str(model_file),
        '--base-vlm', args.base_vlm, '--vjepa-encoder', args.vjepa_encoder]
    if args.unnorm_key:
        plan['model_command'] += ['--unnorm-key', args.unnorm_key]
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    check_path = Path(plan['run_dir']).with_name(Path(plan['run_dir']).name + '_check_policy.json')
    check_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(check_path, plan['policy'])
    for item in plan['evaluations']:
        item['policy_template'] = str(check_path)
    if args.check:
        import subprocess
        codes = [subprocess.call(base.check_command(item), cwd=base.ROOT) for item in plan['evaluations']]
        return int(any(codes))
    return base.launch(args, plan)


if __name__ == '__main__':
    raise SystemExit(main())
