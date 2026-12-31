"""Launch WoG Bridge with the shared simulator evaluator."""
import json
from pathlib import Path
from hazardtwin3d.evaluation import launch_openpi as base


def main():
    p = base.parser()
    p.add_argument('--wog-root', type=Path, default=(Path.home() / "VLA/WoG"))
    p.add_argument('--model-file', type=Path, help='Default: checkpoint/checkpoints/step-002500-epoch-00-loss0.0944.pt')
    p.set_defaults(checkpoint=(Path.home() / "models/WoG/WoG-A"),
                   model_name='wog_bridge', port=8770, action_hz=5,
                   open_loop_horizon=1, parallel_tasks=1, parallel_categories=1)
    args = p.parse_args()
    if not 0 < args.action_hz <= 60 or args.open_loop_horizon < 1:
        p.error('action-hz must be in (0,60] and horizon must be positive')
    if args.open_loop_horizon != 1:
        p.error('WoG temporal ensemble requires horizon 1')
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.model_file = (args.model_file or args.checkpoint / 'checkpoints/step-002500-epoch-00-loss0.0944.pt').expanduser().resolve()
    if not args.model_file.is_file():
        p.error(f'Model file not found: {args.model_file}')
    if args.model_file.parent.name != 'checkpoints' or args.model_file.parents[1] != args.checkpoint:
        p.error('--model-file must be inside --checkpoint/checkpoints to match its config and statistics')
    plan = base.build_plan(args)
    plan['policy'].update(backend='wog', model='wog_bridge',
                          server_model='wog_bridge', timeout_s=600, unnorm_key='bridge_orig',
                          url=f'http://127.0.0.1:{args.port}', model_file=str(args.model_file.resolve()))
    root = args.wog_root.resolve()
    checkpoint = args.checkpoint.resolve()
    plan['model_workdir'] = str(root)
    plan['model_command'] = [str(args.model_python or root / '.venv/bin/python'), '-u',
        str(base.ROOT / 'evaluation/serve_wog.py'), '--wog-root', str(root),
        '--checkpoint', str(checkpoint), '--port', str(args.port),
        '--model-file', str(args.model_file.resolve())]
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
