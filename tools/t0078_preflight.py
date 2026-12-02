"""T0078 exact-attention identity, oracle, gradient and cache preflight."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0073_common as t73
import corpus_bridge_v4 as bridge
from experiment import parameter_digest, seed_all
from splot.attention_backend import (available_backends,
                                     attach_attention_backend,
                                     attention_backend_status,
                                     detach_attention_backend)
from splot.dense import segments
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_device,
                               decode_d2_joint)
from pretraining_stream import IGNORE

EXPECTED_CKPT = "8c02939e12fbf79fb06d96701c761b91dec4e9205a9b2586f19ca186cbdf98df"
EXPECTED_CONFIG = "30f379052c8e4bf413263f320e23b3e24e98ddb4b1b94aa592382999315d77ea"
EXPECTED_PANEL_RAW = "049912b4cb4958f1a99d72ae3a1589115bd5dc6d9db3d08ef783388872012d6f"
EXPECTED_PANEL_CANON = "6bd8f6b695e780db8b13111526064e1234c2de63f2bb1468dd45c65a27772c20"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tokens_for(dataset, row):
    block = dataset.read_block(row["block_id"])
    inputs, _ = t52.collate([block], "cpu")
    plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,))
    runs = sorted(((len(ix), ix) for ix, _ in plans[0]), reverse=True)
    tokens = [block["input_ids"][i] for i in runs[0][1]][:512]
    digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    if digest != row["token_sha256"]:
        raise RuntimeError("prompt hash mismatch")
    return tokens


def tree_close(a, b, atol=1e-5, rtol=1e-5):
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(tree_close(x, y, atol, rtol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a) == set(b) and all(tree_close(a[k], b[k], atol, rtol) for k in a)
    if a is None or b is None:
        return a is b
    return a == b


def cache_close(a, b):
    if a is None or b is None:
        return a is b
    return (a.rows == b.rows and a.loops == b.loops
            and a.readouts == b.readouts and a.algorithm == b.algorithm
            and tree_close(a.states, b.states))


def tree_max_diff(a, b):
    if isinstance(a, torch.Tensor):
        return float((a - b).abs().max()) if a.shape == b.shape else float("inf")
    if isinstance(a, (tuple, list)):
        return max((tree_max_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, dict):
        return max((tree_max_diff(a[k], b[k]) for k in a), default=0.0)
    return 0.0 if a == b else float("inf")


def build(config, checkpoint, device):
    seed_all(config["training"]["seed"])
    model, family, _ = t50.build_model(config, device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("preflight output must be empty")
    config = t73.strict_load(args.config)
    prompts = t73.strict_load(args.prompts)
    plan = t73.strict_load(args.plan)["plan"]
    if sha(args.checkpoint) != EXPECTED_CKPT:
        raise RuntimeError("checkpoint hash mismatch")
    if t73.canonical_sha(config) != EXPECTED_CONFIG:
        raise RuntimeError("config canonical mismatch")
    if t73.raw_sha(args.panel) != EXPECTED_PANEL_RAW or t73.canonical_sha(
            t73.strict_load(args.panel)) != EXPECTED_PANEL_CANON:
        raise RuntimeError("panel identity mismatch")
    if sha(args.prompts) != t73.PROMPTS_SHA:
        raise RuntimeError("prompt file identity mismatch")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    if dataset.manifest_sha256 != t73.MANIFEST:
        raise RuntimeError("manifest mismatch")
    t50.configure_cuda()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.5, torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(args.device)
    result = {"schema": "splot-t0078-preflight-v1",
              "checkpoint_sha256": sha(args.checkpoint),
              "config_sha256": t73.canonical_sha(config),
              "manifest_sha256": dataset.manifest_sha256,
              "panel_raw_sha256": t73.raw_sha(args.panel),
              "panel_canonical_sha256": t73.canonical_sha(t73.strict_load(args.panel)),
              "prompt_file_sha256": sha(args.prompts),
              "inventory": available_backends()}

    def stage(phase, **extra):
        if args.stage is not None:
            payload = {"updated_monotonic": __import__("time").monotonic(),
                       "phase": phase}
            payload.update(extra)
            t73.write_json(args.stage, payload)

    stage("model")
    ref, state = build(config, args.checkpoint, args.device)
    cand, _ = build(config, args.checkpoint, args.device)
    ref_keys = {k: v.clone() for k, v in ref.state_dict().items()}
    attach_attention_backend(cand, backend="tiled")
    result["attachment"] = {
        "backend": attention_backend_status(cand),
        "state_dict_keys_equal": set(ref_keys) == set(cand.state_dict()),
        "state_dict_values_equal": all(torch.equal(ref_keys[k], cand.state_dict()[k])
                                       for k in ref_keys),
    }
    # Cached lower-right parity and exact logits/cache on real prompts.
    stage("parity")
    parity = []
    rows = (prompts["old_prompts"] + prompts["new_prompts"])[:6]
    for row in rows:
        tokens = tokens_for(dataset, row)
        for context in (128, 384):
            prompt = tokens[:context]
            x = torch.tensor([prompt], device=args.device)
            doc = torch.zeros_like(x)
            pos = torch.arange(context, device=args.device)[None, :]
            valid = torch.ones_like(x, dtype=torch.bool)
            with torch.no_grad():
                a = ref(x, doc, pos, valid, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2), use_cache=True)
                b = cand(x, doc, pos, valid, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2), use_cache=True)
            ok = (tree_close(a.logits[2], b.logits[2])
                  and tree_close(a.logits[1], b.logits[1])
                  and tree_close(a.offset2[2], b.offset2[2])
                  and cache_close(a.cache, b.cache))
            parity.append({"prompt_id": row["block_id"], "context": context,
                           "logit_max_abs": float((a.logits[2] - b.logits[2]).abs().max()),
                           "cache_ok": cache_close(a.cache, b.cache),
                           "passed": bool(ok)})
    # Cached single and multi-token append on the same prefix.
    tokens = tokens_for(dataset, rows[0])[:384]
    x = torch.tensor([tokens[:128]], device=args.device)
    doc = torch.zeros_like(x); pos = torch.arange(128, device=args.device)[None, :]
    valid = torch.ones_like(x, dtype=torch.bool)
    with torch.no_grad():
        ra = ref(x, doc, pos, valid, loops=2, readouts=(2,), use_cache=True)
        rb = cand(x, doc, pos, valid, loops=2, readouts=(2,), use_cache=True)
        append_ok = cache_close(ra.cache, rb.cache)
        for count in (1, 2):
            nxt = torch.tensor([tokens[128:128 + count]], device=args.device)
            d2 = torch.zeros_like(nxt); p2 = torch.arange(128, 128 + count,
                                                          device=args.device)[None, :]
            v2 = torch.ones_like(nxt, dtype=torch.bool)
            ja = ref(nxt, d2, p2, v2, loops=2, readouts=(2,), use_cache=True,
                     cache=ra.cache)
            jb = cand(nxt, d2, p2, v2, loops=2, readouts=(2,), use_cache=True,
                      cache=rb.cache)
            append_ok = append_ok and tree_close(ja.logits[2], jb.logits[2]) \
                and cache_close(ja.cache, jb.cache)
    result["append_cache_parity"] = bool(append_ok)
    # Actual A2 gradient and one Muon/AdamW step on a real training batch.
    stage("optimizer")
    batch = plan[0]["block_ids"]
    blocks = [dataset.read_block(i) for i in batch]
    inputs, labels = t52.collate(blocks, args.device)
    ref.train(); cand.train()
    opt_r, _ = t52.build_optimizer(ref, config["training"])
    opt_c, _ = t52.build_optimizer(cand, config["training"])
    opt_r.zero_grad(set_to_none=True); opt_c.zero_grad(set_to_none=True)
    loss_r = t50.objective_for(config)(ref, inputs, labels)
    loss_c = t50.objective_for(config)(cand, inputs, labels)
    loss_r.total.backward(); loss_c.total.backward()
    grad_ok = True
    max_grad = 0.0
    for (name, pr), (_, pc) in zip(ref.named_parameters(), cand.named_parameters()):
        if pr.grad is None and pc.grad is None:
            continue
        if pr.grad is None or pc.grad is None:
            grad_ok = False; continue
        max_grad = max(max_grad, float((pr.grad - pc.grad).abs().max()))
        grad_ok = grad_ok and torch.allclose(pr.grad, pc.grad, atol=1e-5, rtol=1e-5)
    opt_r.step(); opt_c.step()
    model_equal = parameter_digest(ref) == parameter_digest(cand)
    opt_equal = t52.state_digest(opt_r.state_dict()) == t52.state_digest(opt_c.state_dict())
    step_num = 0.0; step_den = 0.0
    for pr, pc in zip(ref.parameters(), cand.parameters()):
        step_num += float(((pr.detach() - pc.detach()) ** 2).sum())
        step_den += float((pr.detach() ** 2).sum())
    rel_step = (step_num ** .5) / (step_den ** .5) if step_den else float("inf")
    opt_num = 0.0; opt_den = 0.0
    for (ar, br) in zip(ref.state_dict().values(), cand.state_dict().values()):
        opt_num += float(((ar.detach() - br.detach()) ** 2).sum())
        opt_den += float((ar.detach() ** 2).sum())
    opt_rel = (opt_num ** .5) / (opt_den ** .5) if opt_den else float("inf")
    result["optimizer_step"] = {
        "loss_max_abs": float((loss_r.total.detach() - loss_c.total.detach()).abs()),
        "grad_max_abs": max_grad, "gradients_allclose": grad_ok,
        "model_digest_equal": model_equal, "optimizer_digest_equal": opt_equal,
        "parameter_step_relative_l2": rel_step, "model_state_relative_l2": opt_rel,
        "loss_finite": bool(torch.isfinite(loss_r.total) and torch.isfinite(loss_c.total)),
    }
    # D2 joint and separate, forced rejection, EOS and cache state.
    stage("mtp")
    ref.eval(); cand.eval()
    prompt = tokens[:128]
    joint_r = DeviceRunner(ref, loops=2, readouts=(1, 2), offset2_depths=(1,))
    joint_c = DeviceRunner(cand, loops=2, readouts=(1, 2), offset2_depths=(1,))
    d0r = decode_d0(DeviceRunner(ref, loops=2, readouts=(2,)),
                    prompt, 32)
    wrong = (d0r.tokens[0] + 1) % config["dense"]["vocab_size"]
    jr = decode_d2_joint(joint_r, prompt, 32)
    jc = decode_d2_joint(joint_c, prompt, 32)
    fr = decode_d2_joint(joint_r, prompt, 2,
                         forced_drafts=[[wrong, d0r.tokens[1]]])
    fc = decode_d2_joint(joint_c, prompt, 2,
                         forced_drafts=[[wrong, d0r.tokens[1]]])
    er = decode_d2_joint(joint_r, prompt, 3, eos=d0r.tokens[0])
    ec = decode_d2_joint(joint_c, prompt, 3, eos=d0r.tokens[0])
    tr = DeviceRunner(ref, loops=2, readouts=(2,))
    tc = DeviceRunner(cand, loops=2, readouts=(2,))
    sr = DeviceRunner(ref, loops=1, readouts=(1,), offset2_depths=(1,))
    sc = DeviceRunner(cand, loops=1, readouts=(1,), offset2_depths=(1,))
    dr = decode_d2_device(tr, sr, prompt, 32)
    dc = decode_d2_device(tc, sc, prompt, 32)
    result["mtp"] = {
        "joint_tokens_equal": jr.tokens == jc.tokens,
        "joint_stats_equal": (jr.accepted, jr.rejected, jr.rounds, jr.correction,
                              jr.bonus, jr.rejected_offsets)
        == (jc.accepted, jc.rejected, jc.rounds, jc.correction, jc.bonus,
            jc.rejected_offsets),
        "joint_cache_ok": cache_close(jr.prefix.cache, jc.prefix.cache),
        "joint_cache_max_diff": tree_max_diff(jr.prefix.cache.states, jc.prefix.cache.states),
        "forced_rejection_equal": fr.tokens == fc.tokens and
        fr.rejected_offsets == fc.rejected_offsets,
        "eos_equal": er.tokens == ec.tokens and er.eos_committed and ec.eos_committed,
        "separate_tokens_equal": dr.tokens == dc.tokens,
        "separate_cache_ok": cache_close(dr.prefix.cache, dc.prefix.cache),
        "separate_cache_max_diff": tree_max_diff(dr.prefix.cache.states, dc.prefix.cache.states),
    }
    result["parity"] = {"rows": parity,
                        "all_passed": all(x["passed"] for x in parity)}
    result["inference_passed"] = (result["parity"]["all_passed"]
                                  and result["append_cache_parity"])
    result["training_passed"] = (grad_ok and rel_step <= 1e-5 and opt_rel <= 1e-5
                                 and result["optimizer_step"]["loss_finite"])
    result["mtp_cache_passed"] = (result["mtp"]["joint_cache_ok"]
                                  and result["mtp"]["separate_cache_ok"])
    result["passed"] = (result["inference_passed"] and result["training_passed"]
                        and result["mtp_cache_passed"])
    result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
    result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(args.device)
    stage("done")
    t73.write_json(out / "preflight.json", result)
    print(json.dumps({k: result[k] for k in
                      ("passed", "attachment", "append_cache_parity",
                       "optimizer_step", "mtp", "parity")}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
