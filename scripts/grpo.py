"""GRPO (Group Relative Policy Optimization) with verifiable rewards, in MLX.

Why this and not more SFT: every supervised method we tried (SNT, LoRA on
self-RFT, 8B distillation) caps at <=+2pp or degrades, because imitating
solutions the model already produces can't raise greedy accuracy. GRPO is
different — it's online RL with a *verifiable* reward (the final answer is
right or wrong), so it directly pushes probability mass onto reasoning paths
that reach correct answers. This is the mechanism behind double-digit math
gains on small models (RLVR / DeepSeek-R1-Zero style).

Algorithm (one step):
  1. Sample a batch of B prompts; for each, roll out G completions at temp T.
  2. Reward r=1 if the parsed final answer matches gold, else 0.
  3. Group-relative advantage  A_i = (r_i - mean_g) / (std_g + eps)  per prompt.
  4. Policy-gradient loss  L = -(1/N) Σ_i A_i · mean_t logπ(token_t)
     over the completion tokens, updating only the LoRA params.
  (No KL term in this minimal form; advantages are group-centered so a fully
  solved or fully failed prompt contributes no gradient.)

Only LoRA parameters are trainable; the ternary base stays frozen, so the
deployed model is base(ternary) + small FP16 adapter.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

sys.path.insert(0, str(Path(__file__).parent))
from eval_gsm8k import SYSTEM, normalise, parse_answer  # noqa: E402

_GB = 1024**3


def setup_memory_safety(mem_gb: float, wired_gb: float, cache_gb: float = 4.0) -> None:
    """Keep MLX well clear of the OS watchdog.

    The crashes were ``watchdog timeout`` panics: capping memory near the GPU's
    48 GB working set starved macOS until it force-rebooted. We instead cap
    *active* memory low, cap *wired* (non-pageable) memory lower still so the OS
    keeps room to breathe, and keep the buffer cache small. Combined with a
    per-step ``clear_cache()`` and micro-batching, true peak stays ~12-15 GB on
    the 64 GB box.
    """
    mx.set_memory_limit(int(mem_gb * _GB))
    mx.set_wired_limit(int(wired_gb * _GB))
    mx.set_cache_limit(int(cache_gb * _GB))


def token_logprobs(model, seqs: mx.array, comp_mask: mx.array):
    """Per-token completion log-probs + aligned mask.

    Returns ``(tok_logp[B, T-1], mask[B, T-1])`` — differentiable through LoRA.
    """
    logits = model(seqs[:, :-1]).astype(mx.float32)          # [B, T-1, V]
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    targets = seqs[:, 1:]                                     # [B, T-1]
    tok_logp = mx.take_along_axis(logp, targets[..., None], axis=-1).squeeze(-1)
    return tok_logp, comp_mask[:, 1:]


def completion_logprobs(model, seqs: mx.array, comp_mask: mx.array) -> mx.array:
    """Mean log-prob of completion tokens for each sequence."""
    tok_logp, m = token_logprobs(model, seqs, comp_mask)
    return (tok_logp * m).sum(axis=-1) / mx.maximum(m.sum(axis=-1), 1.0)


def sample_group(model, tok, prompt_ids: list[int], G: int, max_new: int,
                 temp: float, eos_id: int):
    """Generate G completions for one prompt via mlx_lm's trusted sampler.

    A hand-rolled batched KV-cache loop corrupted all but one sequence in a
    group (G=1 fine, G>1 broken), so we generate the G completions
    sequentially with ``stream_generate`` — slower but matches the proven
    decode path exactly. We collect the sampled token ids so the policy
    log-prob in the loss is computed on the same tokens that were sampled.
    """
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=temp)
    comps: list[list[int]] = []
    for _ in range(G):
        toks: list[int] = []
        for resp in stream_generate(model, tok, prompt_ids, max_tokens=max_new,
                                    sampler=sampler):
            toks.append(int(resp.token))
            if resp.token == eos_id:
                break
        comps.append(toks)
    return comps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Ternary-Bonsai-1.7B-fp32")
    ap.add_argument("--train-jsonl", default="data/gsm8k_train.jsonl")
    ap.add_argument("--out", default="out/grpo")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--micro", type=int, default=8, help="loss micro-batch size")
    ap.add_argument("--save-every", type=int, default=30)
    ap.add_argument("--adv-clip", type=float, default=2.0, help="advantage trust region")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="grad-norm clip")
    ap.add_argument("--kl-beta", type=float, default=0.0,
                    help="KL penalty to a frozen reference (stabilises RL; 0=off)")
    ap.add_argument("--resume", default=None, help="adapter dir to resume LoRA weights from")
    ap.add_argument("--mem-limit-gb", type=float, default=28.0,
                    help="cap MLX active memory (keep well under the 48GB GPU working set)")
    ap.add_argument("--wired-limit-gb", type=float, default=22.0,
                    help="cap wired/non-pageable memory so the OS never starves")
    ap.add_argument("--throttle", type=float, default=0.5,
                    help="seconds to sleep between steps so the OS stays responsive")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Prevent the watchdog-timeout panics that rebooted the machine.
    setup_memory_safety(args.mem_limit_gb, args.wired_limit_gb)

    mx.random.seed(args.seed)
    model, tok = load(args.model)
    lora_cfg = {"rank": args.rank, "dropout": 0.0, "scale": 20.0}
    model.freeze()
    linear_to_lora_layers(model, 28, lora_cfg)
    if args.resume:
        # Continue from a previous GRPO run: load the trained LoRA weights
        # (optimizer state restarts, which is fine for RL continuation).
        model.load_weights(f"{args.resume}/adapters.safetensors", strict=False)
        print(f"resumed LoRA weights from {args.resume}", flush=True)
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"LoRA trainable params: {trainable:,}", flush=True)

    # Frozen reference for the KL anchor. It must mirror the *starting* policy
    # of this run (base + resumed LoRA), so KL keeps us near the good +6.29pp
    # checkpoint rather than dragging back to the bare base.
    ref_model = None
    if args.kl_beta > 0:
        ref_model, _ = load(args.model)
        linear_to_lora_layers(ref_model, 28, lora_cfg)
        if args.resume:
            ref_model.load_weights(f"{args.resume}/adapters.safetensors", strict=False)
        ref_model.freeze()
        print(f"loaded KL reference (mirrors start policy, beta={args.kl_beta})", flush=True)

    records = [json.loads(l) for l in open(args.train_jsonl)]
    eos_id = tok.eos_token_id
    opt = optim.AdamW(learning_rate=args.lr)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    def build_batch(prompt_ids, comps):
        """Pack prompt+completion sequences into padded arrays + masks."""
        seqs, masks = [], []
        maxlen = max(len(prompt_ids) + len(c) for c in comps)
        for c in comps:
            full = prompt_ids + c
            pad = maxlen - len(full)
            seqs.append(full + [eos_id] * pad)
            masks.append([0.0] * len(prompt_ids) + [1.0] * len(c) + [0.0] * pad)
        return mx.array(seqs), mx.array(masks)

    rng = __import__("random").Random(args.seed)
    step = 0
    running_reward = []
    start = time.time()
    while step < args.steps:
        batch = rng.sample(records, args.prompts_per_step)
        # ---- rollout + reward (no grad) ----
        all_seqs, all_masks, all_adv = [], [], []
        step_rewards = []
        for rec in batch:
            q = rec["messages"][1]["content"]
            gold = normalise(rec["messages"][2]["content"].rsplit("####", 1)[-1].strip())
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            pids = tok.encode(prompt)
            comps = sample_group(model, tok, pids, args.group_size, args.max_new,
                                 args.temp, eos_id)
            rewards = []
            for c in comps:
                text = tok.decode(c)
                rewards.append(1.0 if parse_answer(text) == gold else 0.0)
            step_rewards.extend(rewards)
            r = mx.array(rewards)
            mean = r.mean()
            std = mx.sqrt(((r - mean) ** 2).mean())
            if float(std.item()) < 1e-6:
                continue  # no signal (all right or all wrong)
            # Clip advantages to a trust region — large |advantage| × lr is what
            # blew up the unclipped run (loss spiked to -1.5, policy collapsed).
            adv = mx.clip((r - mean) / (std + 1e-4), -args.adv_clip, args.adv_clip)
            seqs, masks = build_batch(pids, comps)
            all_seqs.append(seqs); all_masks.append(masks); all_adv.append(adv)

        acc = sum(step_rewards) / max(len(step_rewards), 1)
        running_reward.append(acc)

        if not all_seqs:
            step += 1
            continue

        # ---- policy-gradient update (micro-batched over all completions) ----
        seqs = _concat_pad(all_seqs, eos_id)
        masks = _concat_pad(all_masks, 0.0)
        adv = mx.concatenate(all_adv)

        def loss_fn(model, seqs, masks, adv, ref_lp):
            lp_tok, m = token_logprobs(model, seqs, masks)     # [b, T-1]
            denom = mx.maximum(m.sum(axis=-1), 1.0)
            pg = -(adv * (lp_tok * m).sum(axis=-1) / denom).mean()
            if args.kl_beta > 0:
                # k3 unbiased, non-negative per-token KL estimator.
                diff = ref_lp - lp_tok
                kl = (mx.exp(diff) - diff - 1.0) * m
                pg = pg + args.kl_beta * (kl.sum(axis=-1) / denom).mean()
            return pg

        # accumulate grads over micro-batches to bound memory
        N = seqs.shape[0]
        loss_and_grad = nn.value_and_grad(model, loss_fn)
        total_loss = 0.0
        from mlx.utils import tree_map
        accum = None
        nmb = 0
        for s in range(0, N, args.micro):
            sl = slice(s, s + args.micro)
            # Reference per-token logps (no grad) for the KL term.
            if ref_model is not None:
                ref_lp, _ = token_logprobs(ref_model, seqs[sl], masks[sl])
                ref_lp = mx.stop_gradient(ref_lp)
            else:
                ref_lp = mx.zeros((seqs[sl].shape[0], seqs[sl].shape[1] - 1))
            l, g = loss_and_grad(model, seqs[sl], masks[sl], adv[sl], ref_lp)
            accum = g if accum is None else tree_map(lambda a, b: a + b, accum, g)
            # Materialise loss AND accumulated grads now, so each micro-batch's
            # activation graph is freed instead of staying lazy and resident
            # until the optimizer step (the leak that hit 62 GB → watchdog panic).
            mx.eval(l, accum)
            total_loss += float(l.item())
            nmb += 1
        accum = tree_map(lambda x: x / nmb, accum)
        # Global grad-norm clip — the other half of the trust region.
        accum, gnorm = optim.clip_grad_norm(accum, args.grad_clip)
        opt.update(model, accum)
        mx.eval(model.trainable_parameters(), opt.state)
        # Release MLX's buffer cache every step so freed activations don't
        # accumulate into OS-starving wired memory.
        mx.clear_cache()

        if step % 5 == 0:
            avg = sum(running_reward[-10:]) / len(running_reward[-10:])
            el = time.time() - start
            peak = mx.get_peak_memory() / _GB
            print(f"step={step:3d} reward={acc:.3f} reward_ma10={avg:.3f} "
                  f"loss={total_loss/max(nmb,1):.4f} gnorm={float(gnorm.item()):.2f} "
                  f"peak_mem={peak:.1f}GB elapsed={el:.0f}s", flush=True)

        if step > 0 and step % args.save_every == 0:
            _save_adapter(model, out / f"step-{step}")
        step += 1
        # Yield to the OS so watchdogd/UI stay responsive under sustained load.
        if args.throttle > 0:
            time.sleep(args.throttle)

    _save_adapter(model, out / "final")
    print(f"final reward_ma = {sum(running_reward[-10:])/max(len(running_reward[-10:]),1):.3f}")


def _concat_pad(arrays, pad_val):
    """Concatenate [n_i, T_i] arrays along axis 0, right-padding to common T."""
    if arrays[0].ndim == 1:
        return mx.concatenate(arrays)
    maxT = max(a.shape[1] for a in arrays)
    out = []
    for a in arrays:
        if a.shape[1] < maxT:
            pad = mx.full((a.shape[0], maxT - a.shape[1]), pad_val, dtype=a.dtype)
            a = mx.concatenate([a, pad], axis=1)
        out.append(a)
    return mx.concatenate(out, axis=0)


def _save_adapter(model, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    adapter = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(d / "adapters.safetensors"), adapter)
    (d / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora",
        "num_layers": 28,
        "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 20.0},
    }, indent=2))


if __name__ == "__main__":
    main()
