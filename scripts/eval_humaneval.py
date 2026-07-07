"""HumanEval pass@1 / pass@N evaluation for Bonsai-style models.

We use the standard HumanEval prompt format (signature + docstring) and run
each generated completion in an isolated subprocess with a wall-clock timeout
against the problem's own test suite.

Two modes:

* ``--samples 1 --temp 0`` — greedy pass@1, the baseline.
* ``--samples N --temp T`` with ``--metric pass_at_n`` — pass@N: a problem
  counts as solved if **any** of the N samples passes the tests. This is the
  standard "model has the capability under sampling" metric.
* ``--metric best_of_n`` — execution-filtered pass@1: pass@1 *if* at least one
  of the N samples passes. Mirrors how a deployed system would use
  self-consistency for code (sample N, return the first one that passes).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _extract_code(text: str, entry_point: str, *, prompt: str = "") -> str:
    """Pull runnable code out of the model output.

    There are two completion styles to handle:

    * **Raw mode** (prompt fed as-is, no chat template) — the model continues
      the function *body* with no ``def`` line. The runnable program is
      ``prompt + text`` (truncated when the body ends).
    * **Chat mode** (prompt wrapped in chat template) — the model returns a
      fenced ```python``` block with the full ``def entry_point(...)`` etc.

    We try chat mode first (looking for a fenced block or an explicit ``def``);
    if neither matches we treat the output as a raw body and prepend the
    original prompt so the function exists.
    """
    # 1) fenced ```python block
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    # 2) the model emitted a full ``def entry_point``
    pat = re.compile(rf"(def\s+{re.escape(entry_point)}\s*\(.*)", re.DOTALL)
    m = pat.search(text)
    if m:
        body = m.group(1)
        lines = body.splitlines()
        out = [lines[0]]
        for line in lines[1:]:
            if (
                line
                and not line.startswith((" ", "\t"))
                and not line.startswith(("def ", "class ", "@", "from ", "import ", "#"))
            ):
                break
            out.append(line)
        return "\n".join(out)
    # 3) raw body — prepend the prompt and trim at the first dedent/sibling def.
    body = text
    lines = body.splitlines()
    trimmed: list[str] = []
    for line in lines:
        if (
            line
            and not line.startswith((" ", "\t"))
            and not line.startswith(("def ", "class ", "@", "from ", "import ", "#", ")"))
        ):
            break
        trimmed.append(line)
    return prompt + "\n".join(trimmed)


def _sandbox_limits(mem_mb: int = 1024, cpu_s: int = 10) -> None:
    """Cap a child process so model-generated code can't freeze the machine.

    Runs in the child (via ``preexec_fn``) before ``exec``. Without these, a
    generated ``[0] * 10**12`` (memory bomb) or ``while True: os.fork()`` (fork
    bomb) thrashes the whole system into a watchdog freeze — the *other* cause
    of the crashes, separate from the MLX memory leak.
    """
    import resource

    gb = 1024 * 1024
    # Address space (virtual memory) — the big one: stops memory bombs.
    _set(resource.RLIMIT_AS, mem_mb * 1024 * 1024)
    # CPU seconds — stops infinite loops burning a core.
    _set(resource.RLIMIT_CPU, cpu_s)
    # Max processes — stops fork bombs.
    _set(resource.RLIMIT_NPROC, 64)
    # Max file size written — stops disk-filling.
    _set(resource.RLIMIT_FSIZE, 32 * gb)


def _set(which, limit) -> None:
    import resource

    try:
        soft, hard = resource.getrlimit(which)
        cap = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
        resource.setrlimit(which, (cap, hard))
    except (ValueError, OSError):
        pass  # best-effort; some limits aren't settable on all platforms


def _rss_mb(pid: int) -> float:
    """Resident memory of ``pid`` in MB via ``ps`` (works on macOS; no psutil)."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=2)
        return int(out.stdout.strip() or 0) / 1024.0
    except Exception:  # noqa: BLE001
        return 0.0


def _run_with_timeout(code: str, timeout_s: float, mem_cap_mb: int = 1500) -> tuple[bool, str]:
    """Execute ``code`` in a sandboxed subprocess; return ``(passed, err)``.

    macOS does **not** enforce ``RLIMIT_AS``, so a generated memory bomb would
    run until the wall-clock timeout — long enough to starve the host into a
    watchdog freeze (the second crash cause). So in addition to the best-effort
    rlimits we actively poll the child's RSS and kill it the moment it exceeds
    ``mem_cap_mb``. This is the macOS-robust guard.
    """
    import threading

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        path = f.name

    killed_for = {"reason": None}
    try:
        proc = subprocess.Popen(
            [sys.executable, path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            preexec_fn=lambda: _sandbox_limits(mem_mb=mem_cap_mb, cpu_s=int(timeout_s) + 1),
        )
    except Exception as e:  # noqa: BLE001
        Path(path).unlink(missing_ok=True)
        return False, f"{type(e).__name__}: {e}"[:200]

    stop = threading.Event()

    def _monitor() -> None:
        # Poll RSS every 50ms; kill if the child balloons past the cap.
        while not stop.wait(0.05):
            if _rss_mb(proc.pid) > mem_cap_mb:
                killed_for["reason"] = "memory"
                proc.kill()
                return

    mon = threading.Thread(target=_monitor, daemon=True)
    mon.start()
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        killed_for["reason"] = killed_for["reason"] or "timeout"
        proc.kill()
        proc.communicate()
        rc = -1
    finally:
        stop.set()
        Path(path).unlink(missing_ok=True)

    if killed_for["reason"]:
        return False, killed_for["reason"]
    if rc == 0:
        return True, ""
    lines = (err or out or "").strip().splitlines()
    return False, (lines[-1] if lines else f"exit {rc}")[:200]


def score_sample(problem: dict, completion: str, *, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Compile a runnable program from the completion and run the test suite.

    The reconstruction is::

        <code that defines entry_point>  # extracted from prompt+completion
        <test suite>
        check(entry_point)
    """
    code_only = _extract_code(
        completion, problem["entry_point"], prompt=problem["prompt"]
    )
    program = (
        code_only
        + "\n\n"
        + problem["test"]
        + f"\n\ncheck({problem['entry_point']})\n"
    )
    return _run_with_timeout(program, timeout_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument(
        "--metric",
        choices=("pass_at_n", "best_of_n"),
        default="pass_at_n",
        help="pass_at_n: any sample passes; best_of_n: return-first-passing pass@1.",
    )
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--problems", type=int, default=None, help="cap for quick smoke runs")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from datasets import load_dataset
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    print(f"Loading {args.model}...")
    model, tok = load(args.model)
    sampler = make_sampler(temp=args.temp) if args.temp > 0 else None

    ds = load_dataset("openai/openai_humaneval", split="test")
    if args.problems:
        ds = ds.select(range(args.problems))
    print(f"HumanEval: {len(ds)} problems")

    passed = 0
    rows = []
    start = time.time()
    # Bonsai is instruct-tuned; raw HumanEval prompts trigger an off-by-one
    # space at the BOS boundary (canonical uses 4-space indent, Bonsai emits 3,
    # IndentationError everywhere). Wrap each problem in a chat turn instead.
    CODER_SYSTEM = (
        "You are an expert Python programmer. Implement the requested "
        "function. Respond with ONE fenced ```python ... ``` block containing "
        "the complete function definition. No commentary outside the block."
    )

    for i, problem in enumerate(ds):
        msgs = [
            {"role": "system", "content": CODER_SYSTEM},
            {
                "role": "user",
                "content": f"```python\n{problem['prompt']}```",
            },
        ]
        chat_prompt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tok.encode(chat_prompt)

        sample_results = []
        any_passed = False
        first_passing_idx = None
        for s in range(args.samples):
            text_parts = []
            for resp in stream_generate(
                model, tok, prompt_ids,
                max_tokens=args.max_tokens,
                sampler=sampler,
            ):
                text_parts.append(resp.text)
            completion = "".join(text_parts)
            ok, err = score_sample(problem, completion, timeout_s=args.timeout)
            sample_results.append({"ok": ok, "err": err[:120]})
            if ok and first_passing_idx is None:
                first_passing_idx = s
                any_passed = True
            elif ok:
                any_passed = True

        if args.metric == "pass_at_n":
            problem_passed = any_passed
        else:  # best_of_n
            problem_passed = first_passing_idx is not None

        passed += int(problem_passed)
        flag = "OK" if problem_passed else "  "
        n_ok = sum(1 for r in sample_results if r["ok"])
        print(f"  [{i+1:3d}/{len(ds)}] {flag} {problem['task_id']:<20s} "
              f"{n_ok}/{args.samples} passed",
              flush=True)
        rows.append({
            "task_id": problem["task_id"],
            "passed": problem_passed,
            "n_passed": n_ok,
            "samples": sample_results,
        })

    acc = passed / len(ds)
    elapsed = time.time() - start
    print(f"\n=== {args.model}  ({args.metric}, N={args.samples}, T={args.temp}) ===")
    print(f"{args.metric}:  {passed}/{len(ds)} = {acc:.2%}")
    print(f"elapsed:  {elapsed:.1f}s ({elapsed/len(ds):.1f}s/problem)")

    if args.out:
        Path(args.out).write_text(
            json.dumps({
                "model": args.model,
                "samples": args.samples,
                "temp": args.temp,
                "metric": args.metric,
                "accuracy": acc,
                "rows": rows,
            }, indent=2)
        )


if __name__ == "__main__":
    main()
