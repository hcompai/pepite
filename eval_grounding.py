"""ScreenSpot-v2 / ScreenSpot-Pro click accuracy for the grounding models other than Holo.

Same loader and scoring as eval_screenspot.py (a click inside the target box counts;
unparsable outputs are misses). Each model gets an adapter: the client-side resize, the
messages, the output parser and the coordinate convention. The server prunes, so the
unpruned and PéPITE conditions differ only in the server that they query.

Adapters:
  uitars15  H Company's evaluation protocol for UI-TARS-1.5: smart resize
            (28, 100*28^2, 16384*28^2), "Action: click(start_box=...)" prompt, first two
            numbers of the output as absolute pixels of the resized image.
  uivenus   H Company's evaluation protocol for UI-Venus: smart resize (28, 2.0M, 4.8M),
            "[x1,y1,x2,y2]" prompt, box center in absolute pixels of the resized image.
  jedi, guiowl, glm41v
            the authors' own grounding protocols (sources in each adapter's docstring).

Usage (server on localhost:8000):
  python eval_grounding.py --adapter uitars15 --dataset ssv2 --data-dir data \
      --out results/uitars15-7b_ssv2_unpruned.jsonl
"""

import argparse
import asyncio
import base64
import collections
import io
import json
import math
import os
import re
import time

from openai import AsyncOpenAI
from PIL import Image

from eval_screenspot import in_bbox, load


def smart_resize(width: int, height: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2.5-VL smart resize, returning (width, height)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return w_bar, h_bar


def first_two_numbers(text: str) -> tuple[float, float] | None:
    """The first two numbers in the text."""
    m = re.search(r".*?(?<!\d)(\d+(?:\.\d+)?)(?!\d).*?(?<!\d)(\d+(?:\.\d+)?)(?!\d)", text)
    return (float(m.group(1)), float(m.group(2))) if m else None


class Adapter:
    resize: tuple[int, int, int] | None = None  # client-side smart resize (factor, min, max); None sends the original
    max_tokens = 512

    def messages(self, b64: str, instruction: str, size: tuple[int, int]) -> list[dict]:
        raise NotImplementedError

    def parse(self, text: str, size: tuple[int, int]) -> tuple[float, float] | None:
        """Fractions (x, y) of the image the model saw, or None."""
        raise NotImplementedError

    @staticmethod
    def image(b64: str) -> dict:
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


class UiTars15(Adapter):
    resize = (28, 100 * 28 * 28, 16384 * 28 * 28)
    prompt = """You are a GUI agent. You are given a task and your skill_output history, with screenshots. You need to perform the next skill_output to complete the task.

## Output Format
```
Action: ...
```

## Action Space
click(start_box='<|box_start|>(x1,y1)<|box_end|>')

## User Instruction"""

    def messages(self, b64, instruction, size):
        return [{"role": "user", "content": [self.image(b64), {"type": "text", "text": self.prompt + "\n" + instruction}]}]

    def parse(self, text, size):
        xy = first_two_numbers(text)
        return (round(xy[0]) / size[0], round(xy[1]) / size[1]) if xy else None


class UiVenus(Adapter):
    resize = (28, 2_000_000, 4_800_000)
    prompt = "Outline the position corresponding to the instruction: {}. The output should be only [x1,y1,x2,y2]."

    def messages(self, b64, instruction, size):
        return [{"role": "user", "content": [self.image(b64), {"type": "text", "text": self.prompt.format(instruction)}]}]

    def parse(self, text, size):
        try:
            box = json.loads(text)
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        except Exception:  # noqa: BLE001 — as in the protocol: unparsable becomes (0, 0)
            x, y = 0, 0
        return round(x) / size[0], round(y) / size[1]


FN_CALL_TEMPLATE = """You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_descs}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""
# Qwen-Agent computer_use tool as shipped in OSWorld-G (evaluation/agent_function_call.py), one JSON line.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "computer_use_tool_osworldg.json")) as _f:
    COMPUTER_USE_TOOL = _f.read().strip()
CLICK_USER = "Please complete the following tasks by clicking using `left_click` function: {}"


def computer_use_system(size: tuple[int, int]) -> str:
    tool = COMPUTER_USE_TOOL.replace("{display_width_px}", str(size[0])).replace("{display_height_px}", str(size[1]))
    return FN_CALL_TEMPLATE.format(tool_descs=tool)


def last_pair(text: str) -> tuple[float, float] | None:
    pairs = re.findall(r"[\[(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\])]", text)
    return (float(pairs[-1][0]), float(pairs[-1][1])) if pairs else None


class Jedi(Adapter):
    """OSWorld-G evaluation/qwen25_vllm_screenspot_{v2,pro}_jedi.py: computer_use tool system prompt with the
    processor's resized size, the left_click user prompt, and an assistant prefill up to "coordinate":. The
    original screenshot is sent and the server's processor resizes it (factor 28, 12544..2116800 pixels), so
    coordinates are absolute pixels of that resized image."""

    processor_resize = (28, 12544, 2116800)
    prefill = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate":'
    request_kwargs = {"extra_body": {"continue_final_message": True, "add_generation_prompt": False}}

    def messages(self, b64, instruction, size):
        return [{"role": "system", "content": computer_use_system(smart_resize(*size, *self.processor_resize))},
                {"role": "user", "content": [self.image(b64), {"type": "text", "text": CLICK_USER.format(instruction)}]},
                {"role": "assistant", "content": self.prefill}]

    def parse(self, text, size):
        xy = last_pair(self.prefill + text)
        w, h = smart_resize(*size, *self.processor_resize)
        return (xy[0] / w, xy[1] / h) if xy else None


class GuiOwl(Adapter):
    """X-PLUG/MobileAgent issue #154 eval gist (grounding_task.py): the left_click user prompt and a computer_use
    tool system prompt for the resized size; the gist does not publish its tool JSON, so we use the OSWorld-G one,
    which defines left_click. Client-side resize to the README's vLLM bound (3136..10035200 pixels), so the
    server keeps the size; coordinates are absolute pixels of that image. Parse: the last (x, y) or [x, y]."""

    resize = (28, 3136, 10035200)

    def messages(self, b64, instruction, size):
        return [{"role": "system", "content": computer_use_system(size)},
                {"role": "user", "content": [self.image(b64), {"type": "text", "text": CLICK_USER.format(instruction)}]}]

    def parse(self, text, size):
        xy = last_pair(text)
        return (xy[0] / size[0], xy[1] / size[1]) if xy else None


class Glm41v(Adapter):
    """zai-org/GLM-V README grounding prompt (no ScreenSpot protocol is published); no system prompt, thinking
    always on, 1024 tokens as in the paper. Boxes are relative, 0-999 per axis, divided by 1000 as in GLM-V's
    skills/glmv-grounding/scripts/utils_boxes.py; the original screenshot is sent."""

    max_tokens = 1024
    prompt = "Help me to locate {} in the image and give me its bounding boxes."
    request_kwargs = {"extra_body": {"skip_special_tokens": False}}

    def messages(self, b64, instruction, size):
        return [{"role": "user", "content": [self.image(b64), {"type": "text", "text": self.prompt.format(instruction)}]}]

    def parse(self, text, size):
        boxes = re.findall(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", text, re.DOTALL)
        if boxes:
            span = boxes[-1]
        else:
            span = text
            for tag in ("<answer>", "</think>"):
                if tag in text:
                    span = text.rsplit(tag, 1)[1]
                    break
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", span)]
        if len(nums) >= 4:
            return (nums[0] + nums[2]) / 2000, (nums[1] + nums[3]) / 2000
        if len(nums) >= 2:
            return nums[0] / 1000, nums[1] / 1000
        return None


ADAPTERS: dict[str, Adapter] = {"uitars15": UiTars15(), "uivenus": UiVenus(), "jedi": Jedi(), "guiowl": GuiOwl(),
                                "glm41v": Glm41v()}


def encode(image_bytes: bytes, resize, downscale: float | None = None) -> tuple[str, tuple[int, int]]:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if downscale:  # the paper's downscaling baseline: shrink the screenshot, then the model's own resize
        img = img.resize((round(img.width * downscale), round(img.height * downscale)), resample=Image.LANCZOS)
    if resize:
        img = img.resize(smart_resize(*img.size, *resize), resample=Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode(), img.size


async def run_one(client, sem, row, args, adapter):
    async with sem:
        t0 = time.time()
        try:
            resp = await client.chat.completions.create(
                model=args.model, messages=adapter.messages(row["b64"], row["instruction"], row["size"]),
                temperature=0, max_tokens=adapter.max_tokens, **getattr(adapter, "request_kwargs", {}))
            content = resp.choices[0].message.content
            usage = resp.usage.model_dump() if resp.usage else {}
            finish, err = resp.choices[0].finish_reason, None
        except Exception as e:  # noqa: BLE001 — a failed request counts as a miss
            content, usage, finish, err = None, {}, None, repr(e)[:300]
    xy = adapter.parse(content, row["size"]) if content else None
    return {"id": row["id"], "bucket": row["bucket"], "data_type": row["data_type"], "bbox": row["bbox"],
            "size": row["size"], "output": content, "xy": xy, "correct": bool(xy and in_bbox(xy, row["bbox"])),
            "parsed": xy is not None, "finish_reason": finish, "usage": usage, "error": err,
            "latency_s": round(time.time() - t0, 3)}


async def main_async(args):
    adapter = ADAPTERS[args.adapter]
    rows = load(args.dataset, args.data_dir)[: args.limit]
    for r in rows:
        r["b64"], r["size"] = encode(r.pop("image"), adapter.resize, args.downscale)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=900)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    results = await asyncio.gather(*(run_one(client, sem, r, args, adapter) for r in rows))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")
    n = len(results)
    acc = sum(r["correct"] for r in results) / n
    by = collections.defaultdict(list)
    for r in results:
        by[r["bucket"]].append(r["correct"])
    summary = {"dataset": args.dataset, "adapter": args.adapter, "downscale": args.downscale, "n": n, "accuracy": round(100 * acc, 2),
               "ci95": round(196 * math.sqrt(acc * (1 - acc) / n), 2),
               "parse_rate": round(100 * sum(r["parsed"] for r in results) / n, 2),
               "truncated": round(100 * sum(r["finish_reason"] == "length" for r in results) / n, 2),
               "errors": sum(r["error"] is not None for r in results),
               "mean_prompt_tokens": round(sum(r["usage"].get("prompt_tokens", 0) for r in results) / n, 1),
               "wall_s": round(time.time() - t0, 1),
               "by_bucket": {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())}}
    with open(args.out.replace(".jsonl", ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", choices=list(ADAPTERS), required=True)
    ap.add_argument("--dataset", choices=["ssv2", "sspro"], required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="model", help="the server's --served-model-name")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--downscale", type=float, default=None, help="per-side factor applied before the adapter's resize, e.g. 0.70711")
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
