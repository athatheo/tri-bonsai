"""GRPO with a code-execution reward (verifiable: does the code pass the tests?).

Same RL machinery as scripts/grpo.py, but the reward for a rollout is whether
the generated function passes the MBPP problem's ``test_list`` in a sandbox.
This is the cleanest verifiable reward for code — no reference solution needed,
just execution. Trains on MBPP train/validation, evaluated on MBPP test (held
out) by scripts/eval_mbpp.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

sys.path.insert(0, str(Path(__file__).parent))
from grpo import (  # noqa: E402
    _GB,
    _concat_pad,
    _save_adapter,
    sample_group,
    setup_memory_safety,
    token_logprobs,
)
from eval_humaneval import _extract_code, _run_with_timeout  # noqa: E402

CODER_SYSTEM = (
    "You are an expert Python programmer. Implement the requested function. "
    "Respond with ONE fenced ```python ... ``` block containing the complete "
    "function definition. No commentary outside the block."
)


def entry_of(tests: list[str]) -> str:
    for t in tests:
        m = re.search(r"assert\s+([a-zA-Z_]\w*)\s*\(", t)
        if m:
            return m.group(1)
    return "solution"


def code_reward(text: str, entry: str, tests: list[str], setup: str) -> float:
    code = _extract_code(text, entry)
    program = code + "\n" + (setup or "") + "\n" + "\n".join(tests) + "\n"
    ok, _ = _run_with_timeout(program, 8.0)
    return 1.0 if ok else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Ternary-Bonsai-1.7B-fp32")
    ap.add_argument("--out", default="out/grpo-code")
    ap.add_argument("--steps", type=int, default=70)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--adv-clip", type=float, default=2.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--mem-limit-gb", type=float, default=28.0)
    ap.add_argument("--wired-limit-gb", type=float, default=22.0)
    ap.add_argument("--throttle", type=float, default=0.5,
                    help="seconds to sleep between steps so the OS stays responsive")
    ap.add_argument("--resume", default=None, help="adapter dir to resume LoRA from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    setup_memory_safety(args.mem_limit_gb, args.wired_limit_gb)
    mx.random.seed(args.seed)

    from datasets import load_dataset
    # Train on MBPP train+validation+prompt (NOT test — that's the eval set).
    ds = load_dataset("mbpp", "full", split="train+validation+prompt")
    problems = [
        {"text": p["text"].strip(), "tests": p["test_list"],
         "setup": p.get("test_setup_code", ""), "entry": entry_of(p["test_list"])}
        for p in ds
    ]
    print(f"MBPP train problems: {len(problems)}", flush=True)

    model, tok = load(args.model)
    lora_cfg = {"rank": 8, "dropout": 0.0, "scale": 20.0}
    model.freeze()
    linear_to_lora_layers(model, 28, lora_cfg)
    if args.resume:
        model.load_weights(f"{args.resume}/adapters.safetensors", strict=False)
        print(f"resumed LoRA from {args.resume}", flush=True)
    print(f"LoRA trainable: {sum(v.size for _, v in tree_flatten(model.trainable_parameters())):,}",
          flush=True)
    eos_id = tok.eos_token_id
    opt = optim.AdamW(learning_rate=args.lr)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    def build_batch(pids, comps):
        maxlen = max(len(pids) + len(c) for c in comps)
        seqs, masks = [], []
        for c in comps:
            full = pids + c; pad = maxlen - len(full)
            seqs.append(full + [eos_id] * pad)
            masks.append([0.0] * len(pids) + [1.0] * len(c) + [0.0] * pad)
        return mx.array(seqs), mx.array(masks)

    rng = __import__("random").Random(args.seed)
    running = []
    start = time.time()
    for step in range(args.steps):
        batch = rng.sample(problems, args.prompts_per_step)
        all_seqs, all_masks, all_adv, step_r = [], [], [], []
        for prob in batch:
            user = (f"{prob['text']}\n\nYour function must satisfy these tests:\n"
                    + "\n".join(prob["tests"]))
            msgs = [{"role": "system", "content": CODER_SYSTEM},
                    {"role": "user", "content": user}]
            pids = tok.encode(tok.apply_chat_template(msgs, tokenize=False,
                                                      add_generation_prompt=True))
            comps = sample_group(model, tok, pids, args.group_size, args.max_new,
                                 args.temp, eos_id)
            rewards = [code_reward(tok.decode(c), prob["entry"], prob["tests"],
                                   prob["setup"]) for c in comps]
            step_r.extend(rewards)
            r = mx.array(rewards); mean = r.mean()
            std = mx.sqrt(((r - mean) ** 2).mean())
            if float(std.item()) < 1e-6:
                continue
            adv = mx.clip((r - mean) / (std + 1e-4), -args.adv_clip, args.adv_clip)
            seqs, masks = build_batch(pids, comps)
            all_seqs.append(seqs); all_masks.append(masks); all_adv.append(adv)

        acc = sum(step_r) / max(len(step_r), 1)
        running.append(acc)
        if not all_seqs:
            continue

        seqs = _concat_pad(all_seqs, eos_id); masks = _concat_pad(all_masks, 0.0)
        adv = mx.concatenate(all_adv)

        def loss_fn(model, seqs, masks, adv):
            lp, m = token_logprobs(model, seqs, masks)
            denom = mx.maximum(m.sum(axis=-1), 1.0)
            return -(adv * (lp * m).sum(axis=-1) / denom).mean()

        N = seqs.shape[0]
        loss_and_grad = nn.value_and_grad(model, loss_fn)
        accum = None; nmb = 0; tl = 0.0
        for s in range(0, N, args.micro):
            sl = slice(s, s + args.micro)
            l, g = loss_and_grad(model, seqs[sl], masks[sl], adv[sl])
            accum = g if accum is None else tree_map(lambda a, b: a + b, accum, g)
            # Eval loss AND grads now so each micro-batch's activation graph is
            # freed instead of staying lazy/resident (the 62 GB watchdog leak).
            mx.eval(l, accum)
            tl += float(l.item())
            nmb += 1
        accum = tree_map(lambda x: x / nmb, accum)
        accum, gnorm = optim.clip_grad_norm(accum, args.grad_clip)
        opt.update(model, accum)
        mx.eval(model.trainable_parameters(), opt.state)
        mx.clear_cache()

        if step % 5 == 0:
            ma = sum(running[-10:]) / len(running[-10:])
            peak = mx.get_peak_memory() / _GB
            print(f"step={step:3d} reward={acc:.3f} reward_ma10={ma:.3f} "
                  f"loss={tl/max(nmb,1):.4f} gnorm={float(gnorm.item()):.2f} "
                  f"peak_mem={peak:.1f}GB elapsed={time.time()-start:.0f}s", flush=True)
        if step > 0 and step % args.save_every == 0:
            _save_adapter(model, out / f"step-{step}")
        if args.throttle > 0:
            time.sleep(args.throttle)
    _save_adapter(model, out / "final")


if __name__ == "__main__":
    main()
