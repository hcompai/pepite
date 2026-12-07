"""Serving benchmark of the paper (Appendix C, Figure 1b).

Each pass issues n grounding requests carrying k screenshots drawn from
ScreenSpot-v2. Every screenshot copy is made unique with +/-2 pixel-value noise,
so no cache can reuse work. Outputs are fixed at 128 tokens (ignore_eos) at
temperature 0. One untimed pass warms the server, then each timed pass runs at a
fixed concurrency and reports requests/s, n divided by the duration of the pass.
Several timed passes show the spread from run to run.

The server must be started with prefix caching and the multimodal processor
cache disabled, e.g.:
  vllm serve Hcompany/Holo-3.1-4B --served-model-name model \
      --no-enable-prefix-caching --mm-processor-cache-gb 0 ...

Usage:
  python bench_throughput.py --data-dir data --k 1 --passes 5 \
      --out results/throughput/holo31-4b_unpruned_k1_boot1.json
"""

import argparse
import asyncio
import base64
import glob
import io
import json
import os
import random
import statistics
import time

import numpy as np
import pyarrow.parquet as pq
from openai import AsyncOpenAI
from PIL import Image

from eval_screenspot import PROMPT, smart_resize_wh


def load_images(data_dir: str) -> list[tuple[Image.Image, str]]:
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "ssv2/*.parquet"))):
        for r in pq.read_table(path, columns=["image", "instruction"]).to_pylist():
            img = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            out.append((Image.open(io.BytesIO(img)).convert("RGB"), r["instruction"]))
    return out


def unique_copy(img: Image.Image, rng: np.random.Generator) -> str:
    """Resize as eval_screenspot.py does, add +/-2 noise to every pixel value, JPEG q90."""
    img = img.resize(smart_resize_wh(*img.size), resample=Image.LANCZOS)
    arr = np.asarray(img, dtype=np.int16)
    arr = np.clip(arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def build_requests(pool, n: int, k: int, seed: int) -> list[list[dict]]:
    rng = np.random.default_rng(seed)
    pick = random.Random(seed)
    reqs = []
    for _ in range(n):
        items = [pool[pick.randrange(len(pool))] for _ in range(k)]
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{unique_copy(img, rng)}"}}
                   for img, _ in items]
        content.append({"type": "text", "text": PROMPT + "\n" + items[-1][1]})
        reqs.append([{"role": "user", "content": content}])
    return reqs


async def one_pass(client, model, reqs, concurrency, extra_body) -> dict:
    sem = asyncio.Semaphore(concurrency)
    lat, prompt_tokens, errors = [], [], 0

    async def go(messages):
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await client.chat.completions.create(
                    model=model, messages=messages, temperature=0, max_tokens=128,
                    extra_body={"ignore_eos": True, **extra_body})
                prompt_tokens.append(r.usage.prompt_tokens)
            except Exception:  # noqa: BLE001
                errors += 1
            lat.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    await asyncio.gather(*(go(m) for m in reqs))
    wall = time.perf_counter() - t0
    return {"req_per_s": len(reqs) / wall, "wall_s": wall, "errors": errors,
            "mean_prompt_tokens": statistics.mean(prompt_tokens) if prompt_tokens else None,
            "p50_latency_s": statistics.median(lat), "p90_latency_s": sorted(lat)[int(0.9 * len(lat)) - 1]}


async def main_async(args):
    pool = load_images(args.data_dir)
    extra_body = json.loads(args.extra_body) if args.extra_body else {}
    # Pre-build every pass's payloads so image generation never sits inside the timed window.
    passes = [build_requests(pool, args.n, args.k, seed=args.seed + p) for p in range(args.passes + 1)]
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    warm = await one_pass(client, args.model, passes[0], args.concurrency, extra_body)
    timed = [await one_pass(client, args.model, reqs, args.concurrency, extra_body) for reqs in passes[1:]]
    rps = [t["req_per_s"] for t in timed]
    summary = {"k": args.k, "n": args.n, "concurrency": args.concurrency, "extra_body": extra_body,
               "warm": warm, "timed": timed, "req_per_s_mean": statistics.mean(rps),
               "req_per_s_std": statistics.stdev(rps) if len(rps) > 1 else 0.0,
               "req_per_s_min": min(rps), "req_per_s_max": max(rps)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("timed", "warm")}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--k", type=int, default=1, help="screenshots per request")
    ap.add_argument("--n", type=int, default=256, help="requests per pass")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--passes", type=int, default=5, help="timed passes after one untimed warm pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="model", help="the server's --served-model-name")
    ap.add_argument("--extra-body", default=None, help="JSON merged into every request")
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
