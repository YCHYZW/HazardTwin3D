"""Launch UniVLA LIBERO with the shared simulator evaluator."""
import json
from pathlib import Path
from hazardtwin3d.evaluation import launch_openpi as base


def main():
    p = base.parser('libero_safety')
    p.add_argument('--univla-root', type=Path, default=(Path.home() / "VLA/UniVLA"))
    p.add_argument('--action-decoder', type=Path, help='Default: checkpoint/action_decoder.pt')
    p.add_argument('--unnorm-key', default='libero_10_no_noops', help='Matching LIBERO dataset key in checkpoint statistics')
    p.add_argument('--window-size', type=int, default=12)
    p.set_defaults(checkpoint=(Path.home() / "models/univla-7b-224-sft-libero/univla-libero-10"),
                   model_name='univla_libero', port=8768, action_hz=20,
                   open_loop_horizon=1, parallel_tasks=1, parallel_categories=1)
    args = p.parse_args()
    if not 0 < args.action_hz <= 60 or args.open_loop_horizon < 1:
        p.error('action-hz must be in (0,60] and horizon must be positive')
    if args.open_loop_horizon != 1 or args.window_size < 1:
        p.error('UniVLA temporal aggregation requires horizon 1 and positive window-size')
    plan = base.build_plan(args)
    plan['policy'].update(backend='univla', model='univla_libero',
                          server_model='univla_libero', timeout_s=600,
                          unnorm_key=args.unnorm_key, window_size=args.window_size,
                          action_decoder=str((args.action_decoder or args.checkpoint / 'action_decoder.pt').resolve()))
    root = args.univla_root.resolve()
    checkpoint = args.checkpoint.resolve()
    plan['model_workdir'] = str(root)
    plan['model_command'] = [str(args.model_python or root / '.venv/bin/python'), '-u',
        str(base.ROOT / 'evaluation/serve_univla.py'), '--univla-root', str(root),
        '--checkpoint', str(checkpoint), '--port', str(args.port),
        '--client-src', plan['policy']['client_src'], '--action-decoder',
        str(args.action_decoder or checkpoint / 'action_decoder.pt'), '--unnorm-key', args.unnorm_key,
        '--window-size', str(args.window_size)]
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
