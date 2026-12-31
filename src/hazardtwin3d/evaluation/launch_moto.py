"""Moto launcher sharing task selection, resume and process lifecycle with OpenPI."""
import json
from pathlib import Path
from hazardtwin3d.evaluation import launch_openpi as base


def main():
    p = base.parser()
    p.add_argument('--use-target-pose', action=__import__('argparse').BooleanOptionalAction, default=True)
    p.add_argument('--moto-root', type=Path, default=(Path.home() / "VLA/Moto"))
    p.add_argument('--vit-model-path', type=Path, default=(Path.home() / "models/vit-mae-large"))
    p.add_argument('--t5-model-path', type=Path, default=(Path.home() / "models/t5-base"))
    p.add_argument('--position-scale', type=float, default=0.02, help='CALVIN max_rel_pos * magic_scaling_factor_pos (meters)')
    p.add_argument('--rotation-scale', type=float, default=0.05, help='CALVIN max_rel_orn * magic_scaling_factor_orn (radians)')
    p.set_defaults(model_name='moto', checkpoint=(Path.home() / "models/Moto/moto_gpt_finetuned_on_calvin"),
                   port=8767, action_hz=30, open_loop_horizon=8, parallel_tasks=1, parallel_categories=1)
    args = p.parse_args()
    if args.action_hz is None or not 0 < args.action_hz <= 60:
        p.error('--action-hz must be in (0,60]')
    if not all(0 < x < float('inf') for x in (args.position_scale, args.rotation_scale)):
        p.error('action scales must be positive and finite')
    if args.open_loop_horizon < 1:
        p.error('open-loop-horizon must be positive')
    if 'rt1' in args.checkpoint.name.lower() or 'pretrained' in args.checkpoint.name.lower():
        p.error('This adapter requires a CALVIN action-finetuned checkpoint, not RT-1 or motion pretraining weights')
    plan = base.build_plan(args)
    policy = dict(backend='moto', model='moto', server_family='moto', checkpoint=str(args.checkpoint.resolve()),
                  url=f'ws://127.0.0.1:{args.port}', client_src=plan['policy']['client_src'],
                  action_hz=args.action_hz, position_scale=args.position_scale,
                  rotation_scale=args.rotation_scale, use_target_pose=args.use_target_pose, open_loop_horizon=args.open_loop_horizon,
                  external_camera=args.external_camera, wrist_camera=args.wrist_camera, timeout_s=600)
    plan['policy'] = policy
    plan['model_workdir'] = str(args.moto_root.resolve())
    plan['model_command'] = [str(args.model_python or args.moto_root / '.venv/bin/python'), '-u',
        str(base.ROOT / 'evaluation/serve_moto.py'), '--moto-root', str(args.moto_root.resolve()),
        '--checkpoint', str(args.checkpoint.resolve()), '--port', str(args.port),
        '--client-src', policy['client_src'], '--t5-path', str(args.t5_model_path),
        '--vit-path', str(args.vit_model_path), '--horizon', str(args.open_loop_horizon)]
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    # The checker needs the generated Moto policy rather than a DROID template.
    check_path = Path(plan['run_dir']).with_name(Path(plan['run_dir']).name + '_check_policy.json')
    check_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(check_path, policy)
    for item in plan['evaluations']:
        item['policy_template'] = str(check_path)
    if args.check:
        import subprocess
        return int(any(subprocess.call(base.check_command(item), cwd=base.ROOT) for item in plan['evaluations']))
    return base.launch(args, plan)


if __name__ == '__main__':
    raise SystemExit(main())
