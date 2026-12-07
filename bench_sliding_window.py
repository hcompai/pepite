"""Agent-style serving benchmark: sliding window of screenshots, caches enabled.

Each trajectory is a closed loop of `steps` requests. Step t carries the last
`window` screenshots (t-window+1 .. t); older screenshots are replaced by a
text placeholder and every past step keeps a short synthetic action as the
assistant turn, so both conditions see identical text. A screenshot is encoded once
and its bytes are reused while it stays in the window, so its multimodal hash
recurs across consecutive requests and any embedding cache can serve it.
Screenshots are distinct across trajectories and passes (+/-2 noise, as in
bench_throughput.py), so reuse only comes from the window.

All trajectories run concurrently. One untimed pass warms the server, then each
timed pass reports steps/s, time to first token, and the deltas of the server's
cache counters (/metrics).

The server runs with the caches under test, e.g.:
  vllm serve Hcompany/Holo-3.1-4B --served-model-name model \
      --mm-processor-cache-gb 60 --mm-processor-cache-type shm ...

Usage:
  python bench_sliding_window.py --data-dir data --trajectories 64 --steps 12 --window 3 \
      --passes 3 --out results/agent/holo31-4b_pepite_boot1.json
"""

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import time
import urllib.request

import numpy as np
from openai import AsyncOpenAI

from bench_throughput import load_images, unique_copy
from eval_screenspot import PROMPT

COUNTERS = ("prompt_tokens", "generation_tokens", "prefix_cache_queries", "prefix_cache_hits",
            "mm_cache_queries", "mm_cache_hits")


def scrape(metrics_url: str) -> dict:
    """Cumulative counters summed over label sets, keyed without the vllm: prefix."""
    text = urllib.request.urlopen(metrics_url, timeout=30).read().decode()
    out = dict.fromkeys(COUNTERS, 0.0)
    for line in text.splitlines():
        m = re.match(r"vllm:(\w+?)(?:_total)?(?:\{.*\})? ([0-9.eE+-]+)$", line)
        if m and m.group(1) in out:
            out[m.group(1)] += float(m.group(2))
    return out


def build_pass(pool, trajectories: int, steps: int, seed: int) -> list[list[tuple[str, str, str]]]:
    """Per trajectory, per step: (screenshot base64, instruction, synthetic action)."""
    rng = np.random.default_rng(seed)
    pick = random.Random(seed)
    out = []
    for _ in range(trajectories):
        items = pick.sample(pool, steps)
        out.append([(unique_copy(img, rng), instr,
                     json.dumps({"action": "click", "x": pick.randrange(1000), "y": pick.randrange(1000)}))
                    for img, instr in items])
    return out


def step_messages(traj, t: int, window: int) -> list[dict]:
    def image(b64):
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}

    messages = []
    for j in range(t):
        if j > t - window:
            content = [image(traj[j][0]), {"type": "text", "text": f"Screenshot at step {j + 1}."}]
        else:
            content = [{"type": "text", "text": f"Screenshot at step {j + 1} omitted."}]
        messages += [{"role": "user", "content": content}, {"role": "assistant", "content": traj[j][2]}]
    messages.append({"role": "user", "content": [image(traj[t][0]),
                                                  {"type": "text", "text": PROMPT + "\n" + traj[t][1]}]})
    return messages


async def one_pass(client, args, trajs, extra_body) -> dict:
    ttft, lat, prompt_tokens, errors = [], [], [], 0

    async def run(traj):
        nonlocal errors
        for t in range(len(traj)):
            t0 = time.perf_counter()
            first = None
            try:
                stream = await client.chat.completions.create(
                    model=args.model, messages=step_messages(traj, t, args.window), temperature=0,
                    max_tokens=args.max_tokens, stream=True, stream_options={"include_usage": True},
                    extra_body={"ignore_eos": True, **extra_body})
                async for chunk in stream:
                    if first is None and chunk.choices and chunk.choices[0].delta.content:
                        first = time.perf_counter() - t0
                    if chunk.usage:
                        prompt_tokens.append(chunk.usage.prompt_tokens)
            except Exception:  # noqa: BLE001
                errors += 1
                continue
            lat.append(time.perf_counter() - t0)
            if first is not None:
                ttft.append(first)

    before = scrape(args.metrics_url)
    t0 = time.perf_counter()
    await asyncio.gather(*(run(tr) for tr in trajs))
    wall = time.perf_counter() - t0
    after = scrape(args.metrics_url)
    n = sum(len(tr) for tr in trajs)
    q = lambda xs, p: sorted(xs)[max(0, int(p * len(xs)) - 1)]  # noqa: E731
    return {"steps_per_s": n / wall, "wall_s": wall, "steps": n, "errors": errors,
            "mean_prompt_tokens": statistics.mean(prompt_tokens) if prompt_tokens else None,
            "ttft_p50_s": statistics.median(ttft), "ttft_p90_s": q(ttft, 0.9),
            "latency_p50_s": statistics.median(lat), "latency_p90_s": q(lat, 0.9),
            "counters": {k: after[k] - before.get(k, 0.0) for k in after}}


async def main_async(args):
    pool = load_images(args.data_dir)
    extra_body = json.loads(args.extra_body) if args.extra_body else {}
    # Pre-build every pass's payloads so image generation never sits inside the timed window.
    passes = [build_pass(pool, args.trajectories, args.steps, seed=args.seed + p) for p in range(args.passes + 1)]
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    warm = await one_pass(client, args, passes[0], extra_body)
    timed = [await one_pass(client, args, trajs, extra_body) for trajs in passes[1:]]
    sps = [t["steps_per_s"] for t in timed]
    summary = {"trajectories": args.trajectories, "steps": args.steps, "window": args.window,
               "max_tokens": args.max_tokens, "extra_body": extra_body, "warm": warm, "timed": timed,
               "steps_per_s_mean": statistics.mean(sps),
               "steps_per_s_std": statistics.stdev(sps) if len(sps) > 1 else 0.0,
               "ttft_p50_s_mean": statistics.mean(t["ttft_p50_s"] for t in timed)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("timed", "warm")}
                     | {"counters": timed[-1]["counters"]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--trajectories", type=int, default=64, help="concurrent agent trajectories")
    ap.add_argument("--steps", type=int, default=12, help="requests per trajectory")
    ap.add_argument("--window", type=int, default=3, help="screenshots per request (current + previous)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--passes", type=int, default=3, help="timed passes after one untimed warm pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--metrics-url", default="http://localhost:8000/metrics")
    ap.add_argument("--model", default="model", help="the server's --served-model-name")
    ap.add_argument("--extra-body", default=None, help="JSON merged into every request")
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
