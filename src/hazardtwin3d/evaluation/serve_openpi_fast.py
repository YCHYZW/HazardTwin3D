"""Serve the released FAST DROID policy using its existing local action tokenizer.

The tokenizer path override follows openpi/tools/run_maldataset_openpi_probe.py.
All image/state transforms, token decoding and unnormalization remain in OpenPI.
"""
import argparse
import contextvars
import dataclasses
import json
import logging
from pathlib import Path
import sys
import time

_diagnostic_request = contextvars.ContextVar("fast_diagnostic_request", default=None)


def describe_token_stages(tokenizer, tokens, horizon, dimension):
    """Observe official extraction boundaries without repairing or padding tokens."""
    import numpy as np
    pg, fast = tokenizer._paligemma_tokenizer, tokenizer._fast_tokenizer
    sequence = np.asarray(tokens).astype(np.int32).tolist()
    text = pg.decode(sequence)
    mapped = pg.vocab_size() - 1 - tokenizer._fast_skip_tokens - np.asarray(sequence)
    positions = np.flatnonzero((mapped >= 0) & (mapped < fast.vocab_size))
    direct_ids = mapped[positions].tolist()
    direct_text = fast.bpe_tokenizer.decode(direct_ids)
    result = dict(generated_tokens=sequence, paligemma_decoded_text=text,
                  expected_coefficients=horizon * dimension,
                  generated_action_token_candidate_positions=positions.tolist(),
                  generated_action_token_candidates=direct_ids,
                  candidate_bpe_text=direct_text, candidate_coefficients=len(direct_text),
                  action_marker_present="Action: " in text)
    if "Action: " in text:
        before_strip = text.split("Action: ")[1].split("|")[0]
        extracted = before_strip.strip()
        reencoded = np.asarray(pg.encode(extracted))
        ids = tokenizer._act_tokens_to_paligemma_tokens(reencoded).tolist()
        decoded = fast.bpe_tokenizer.decode(ids)
        result.update(action_text_before_strip=before_strip, action_text=extracted,
                      reencoded_paligemma_tokens=reencoded.tolist(), fast_tokens=ids,
                      bpe_text=decoded, coefficient_count=len(decoded),
                      dct_coefficients=[ord(c) + fast.min_token for c in decoded])
    result["decode_input_valid"] = (result.get("coefficient_count") == horizon * dimension)
    return result


def diagnostic_tokenizer_class():
    from openpi.models.tokenizer import FASTTokenizer

    class DiagnosticFASTTokenizer(FASTTokenizer):
        def extract_actions(self, tokens, action_horizon, action_dim):
            context = _diagnostic_request.get()
            if context is not None:
                try:
                    context.update(describe_token_stages(self, tokens, action_horizon, action_dim))
                except Exception as exc:
                    context["diagnostic_error"] = repr(exc)
                logging.info("FAST_DIAGNOSTIC %s", json.dumps(dict(context, phase="before_decode")))
            # The original decoder, including its original fallback, executes exactly once.
            actions = super().extract_actions(tokens, action_horizon, action_dim)
            if context is not None:
                logging.info("FAST_DIAGNOSTIC %s", json.dumps(dict(
                    server_request_index=context["server_request_index"], phase="after_decode",
                    normalized_actions=actions.tolist())))
            return actions

    return DiagnosticFASTTokenizer


class DiagnosticPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.calls = 0

    @property
    def metadata(self):
        return self.policy.metadata

    def infer(self, obs):
        context = dict(server_request_index=self.calls, received_at_unix=time.time(),
                       prompt=obs.get("prompt"),
                       measured_arm_joints=obs["observation/joint_position"].tolist())
        self.calls += 1
        token = _diagnostic_request.set(context)
        try:
            result = self.policy.infer(obs)
            logging.info("FAST_DIAGNOSTIC %s", json.dumps(dict(
                server_request_index=context["server_request_index"], phase="after_output_transforms",
                physical_actions=result["actions"].tolist())))
            result["fast_diagnostic"] = {key: context[key] for key in (
                "server_request_index", "coefficient_count", "expected_coefficients",
                "decode_input_valid", "diagnostic_error") if key in context}
            return result
        finally:
            _diagnostic_request.reset(token)

if __package__ in (None, ""):
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != script_dir]
    sys.path.insert(0, str(script_dir.parent))


def local_tokenizer_config(train_config, tokenizer_path):
    if train_config.name != "pi0_fast_droid":
        raise ValueError("This entrypoint only serves pi0_fast_droid")
    kwargs = dict(train_config.model.fast_model_tokenizer_kwargs or {})
    kwargs["fast_tokenizer_path"] = str(Path(tokenizer_path).expanduser().resolve())
    return dataclasses.replace(train_config, model=dataclasses.replace(
        train_config.model, fast_model_tokenizer_kwargs=kwargs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["policy:checkpoint"])
    parser.add_argument("--policy.config", dest="config", choices=["pi0_fast_droid"], required=True)
    parser.add_argument("--policy.dir", dest="checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--fast-tokenizer-path", type=Path, required=True)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--diagnostic", action="store_true",
                        help="Log token boundaries to model.log; preserve official decoding behavior")
    args = parser.parse_args()
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    train_config = local_tokenizer_config(config.get_config(args.config), args.fast_tokenizer_path)
    if args.diagnostic:
        train_config = dataclasses.replace(train_config, model=dataclasses.replace(
            train_config.model, fast_model_tokenizer=diagnostic_tokenizer_class()))
    for filename in ("processor_config.json", "tokenizer.json", "processing_action_tokenizer.py"):
        if not (args.fast_tokenizer_path / filename).is_file():
            raise FileNotFoundError(args.fast_tokenizer_path / filename)
    data = train_config.data.create(train_config.assets_dirs, train_config.model)
    metadata = dict(model=args.config, checkpoint=str(args.checkpoint.resolve()),
                    action_hz=15, action_horizon=train_config.model.action_horizon,
                    action_dim=train_config.model.action_dim,
                    fast_tokenizer_path=str(args.fast_tokenizer_path.resolve()),
                    normalization="quantile" if data.use_quantile_norm else "mean_std",
                    action_space="droid_joint_velocity", gripper_action_space="position")
    logging.info("FAST deployment contract: %s", metadata)
    if args.check_imports:
        print("FAST imports and official input/output tokenizer transforms ready; no weights loaded.", flush=True)
        return
    policy = policy_config.create_trained_policy(train_config, args.checkpoint.resolve())
    if args.diagnostic:
        policy = DiagnosticPolicy(policy)
    logging.info("FAST checkpoint loaded: %s", args.checkpoint.resolve())
    websocket_policy_server.WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port,
                                                  metadata={**policy.metadata, **metadata}).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
