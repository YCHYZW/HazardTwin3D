"""Launch Cosmos Policy LIBERO with the shared simulator evaluator."""
import json
from pathlib import Path
from hazardtwin3d.evaluation import launch_openpi as base


def main():
    p = base.parser('libero_safety')
    p.add_argument('--cosmos-root', type=Path, default=(Path.home() / "VLA/cosmos-policy"))
    p.add_argument('--t5-embeddings', type=Path, help='Precomputed embeddings including evaluation instructions')
    p.set_defaults(checkpoint=(Path.home() / "models/Cosmos-Policy-LIBERO-Predict2-2B"),
                   model_name='cosmos_policy_libero', port=8766, action_hz=20,
                   open_loop_horizon=16, parallel_tasks=1, parallel_categories=1)
    args = p.parse_args()
    if not 0 < args.action_hz <= 60 or args.open_loop_horizon < 1:
        p.error('action-hz must be in (0,60] and horizon must be positive')
    plan = base.build_plan(args)
    plan['policy'].update(backend='cosmos_policy', model='cosmos_policy_libero',
                          server_model='cosmos_policy_libero', timeout_s=600)
    root = args.cosmos_root.resolve()
    checkpoint = args.checkpoint.resolve()
    plan['model_workdir'] = str(root)
    plan['model_command'] = [str(args.model_python or root / '.venv/bin/python'), '-u',
        str(base.ROOT / 'evaluation/serve_cosmos_policy.py'), '--cosmos-root', str(root),
        '--checkpoint', str(checkpoint), '--port', str(args.port),
        '--client-src', plan['policy']['client_src'], '--t5-embeddings',
        str(args.t5_embeddings or checkpoint / 'libero_t5_embeddings.pkl')]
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
