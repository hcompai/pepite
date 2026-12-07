"""ScreenSpot-v2 / ScreenSpot-Pro click accuracy against an OpenAI-compatible vLLM server.

Follows H Company's evaluation protocol for the Holo models: the structured localization
prompt, coordinates normalized to 0-1000, the Qwen3-VL smart resize on the client and JPEG
quality 90. A click inside the target box counts as correct; an output that cannot be parsed
counts as a miss.

Protocols:
  official      structured outputs (JSON schema), thinking off, max_tokens 32
  free          free decoding, the chat template's default thinking, max_tokens 512
  free_nothink  as `free`, with thinking off

The server prunes, so the unpruned and pruned conditions differ only in the flags that the
server was started with (--image-pruning-rate, --image-pruning-method).

Usage (server on localhost:8000):
  python eval_screenspot.py --dataset ssv2 --data-dir data --out results/holo31-4b_ssv2_pepite.jsonl
"""

import argparse
import asyncio
import base64
import collections
import glob
import io
import json
import math
import os
import re
import time

import pyarrow.parquet as pq
from openai import AsyncOpenAI
from PIL import Image

# H Company's structured localization prompt for Holo models, coordinates normalized to 0-1000.
SCHEMA = {
    "properties": {
        "x": {"description": "The x coordinate, normalized between 0 and 1000", "maximum": 1000, "minimum": 0, "title": "X", "type": "integer"},
        "y": {"description": "The y coordinate, normalized between 0 and 1000", "maximum": 1000, "minimum": 0, "title": "Y", "type": "integer"},
    },
    "required": ["x", "y"],
    "title": "VisualLocalizerOutput",
    "type": "object",
}
PROMPT = (
    "Localize an element on the GUI image according to the provided target and output a click position.\n"
    f"     * You must output a valid JSON following the format: {SCHEMA!r}\n"
    "     Your target is:"
)

# Qwen3-VL smart resize: patch factor, minimum and maximum pixels.
FACTOR, MIN_PIXELS, MAX_PIXELS = 32, 64 * 32 * 32, 16384 * 32 * 32

PROTOCOLS = {
    "official": {"max_tokens": 32, "structured": True, "thinking": False},
    "free": {"max_tokens": 512, "structured": False, "thinking": None},
    "free_nothink": {"max_tokens": 512, "structured": False, "thinking": False},
}


def smart_resize_wh(width: int, height: int) -> tuple[int, int]:
    """Qwen3-VL smart resize, returning (width, height)."""
    h_bar = round(height / FACTOR) * FACTOR
    w_bar = round(width / FACTOR) * FACTOR
    if h_bar * w_bar > MAX_PIXELS:
        beta = math.sqrt((height * width) / MAX_PIXELS)
        h_bar = math.floor(height / beta / FACTOR) * FACTOR
        w_bar = math.floor(width / beta / FACTOR) * FACTOR
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    return w_bar, h_bar


def encode(image_bytes: bytes, downscale: float | None = None) -> str:
    img = Image.open(io.BytesIO(image_bytes))
    if downscale:  # the paper's downscaling baseline: shrink the screenshot, then the usual resize
        img = img.resize((round(img.width * downscale), round(img.height * downscale)), resample=Image.LANCZOS)
    img = img.resize(smart_resize_wh(*img.size), resample=Image.LANCZOS).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def load(dataset: str, data_dir: str) -> list[dict]:
    pattern = {"ssv2": "ssv2/*.parquet", "sspro": "sspro/*.parquet"}[dataset]
    rows = []
    for path in sorted(glob.glob(os.path.join(data_dir, pattern))):
        t = pq.read_table(path).to_pylist()
        for i, r in enumerate(t):
            img = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            rid = r.get("row_id") or f"{os.path.basename(path)}:{i}"
            bucket = r.get("bucket") or f"{r['file_name'].split('_')[0]}_{r['data_type']}"
            rows.append({"id": rid, "image": img, "instruction": r["instruction"], "bbox": list(r["bbox"]),
                         "bucket": bucket, "data_type": r["data_type"]})
    return rows


def parse(text: str | None) -> tuple[float, float] | None:
    """JSON {x, y} first, then the first two numbers in the text."""
    if not text:
        return None
    try:
        obj = json.loads(text)
        return float(obj["x"]) / 1000, float(obj["y"]) / 1000
    except (ValueError, KeyError, TypeError):
        pass
    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            return float(obj["x"]) / 1000, float(obj["y"]) / 1000
        except (ValueError, KeyError, TypeError):
            pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if len(nums) >= 2:
        return float(nums[0]) / 1000, float(nums[1]) / 1000
    return None


def in_bbox(xy, bbox) -> bool:
    x, y = xy
    l, t, r, b = bbox
    return l <= x <= r and t <= y <= b


async def run_one(client, sem, row, args, proto, extra_body):
    body = dict(extra_body)
    if proto["structured"]:
        body["structured_outputs"] = {"json": SCHEMA}
    if proto["thinking"] is not None:
        body.setdefault("chat_template_kwargs", {}).update(
            {"enable_thinking": proto["thinking"], "thinking": proto["thinking"]})
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{row['b64']}"}},
        {"type": "text", "text": PROMPT + "\n" + row["instruction"]},
    ]}]
    async with sem:
        t0 = time.time()
        try:
            resp = await client.chat.completions.create(
                model=args.model, messages=messages, temperature=0, max_tokens=proto["max_tokens"],
                extra_body=body)
            msg = resp.choices[0].message
            content = msg.content or getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            usage = resp.usage.model_dump() if resp.usage else {}
            finish = resp.choices[0].finish_reason
            err = None
        except Exception as e:  # noqa: BLE001 — a failed request counts as a miss
            content, usage, finish, err = None, {}, None, repr(e)[:300]
    xy = parse(content)
    return {"id": row["id"], "bucket": row["bucket"], "data_type": row["data_type"], "bbox": row["bbox"],
            "output": content, "xy": xy, "correct": bool(xy and in_bbox(xy, row["bbox"])),
            "parsed": xy is not None, "finish_reason": finish, "usage": usage, "error": err,
            "latency_s": round(time.time() - t0, 3)}


async def main_async(args):
    rows = load(args.dataset, args.data_dir)
    if args.limit:
        rows = rows[: args.limit]
    for r in rows:
        r["b64"] = encode(r.pop("image"), args.downscale)
    proto = PROTOCOLS[args.protocol]
    extra_body = json.loads(args.extra_body) if args.extra_body else {}
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    results = await asyncio.gather(*(run_one(client, sem, r, args, proto, extra_body) for r in rows))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")
    n = len(results)
    acc = sum(r["correct"] for r in results) / n
    parse_rate = sum(r["parsed"] for r in results) / n
    trunc = sum(r["finish_reason"] == "length" for r in results) / n
    se = math.sqrt(acc * (1 - acc) / n)
    by = collections.defaultdict(list)
    for r in results:
        by[r["bucket"]].append(r["correct"])
    summary = {"dataset": args.dataset, "protocol": args.protocol, "extra_body": extra_body, "downscale": args.downscale, "n": n,
               "accuracy": round(100 * acc, 2), "ci95": round(196 * se, 2), "parse_rate": round(100 * parse_rate, 2),
               "truncated": round(100 * trunc, 2), "errors": sum(r["error"] is not None for r in results),
               "mean_prompt_tokens": round(sum(r["usage"].get("prompt_tokens", 0) for r in results) / n, 1),
               "wall_s": round(time.time() - t0, 1),
               "by_bucket": {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())}}
    with open(args.out.replace(".jsonl", ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["ssv2", "sspro"], required=True)
    ap.add_argument("--data-dir", required=True, help="dir containing ssv2/*.parquet and sspro/*.parquet")
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="official")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="model", help="the server's --served-model-name")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--extra-body", default=None, help="JSON merged into every request")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--downscale", type=float, default=None, help="per-side factor applied before the smart resize, e.g. 0.70711")
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
