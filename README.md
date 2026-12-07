# PéPITE experiments

Experiment code for "PéPITE: Position-Preserving Image Token Exclusion for Efficient GUI Grounding" ([arXiv:2612.01720](https://arxiv.org/abs/2612.01720), SLM-Agents workshop at NeurIPS 2026).

After the vision encoder, PéPITE drops the image tokens that are, on average, most similar to the other tokens of the same image. Each kept token stays at its original M-RoPE position.

The pruning code is in vLLM, on the branch [`image-token-pruning`](https://github.com/h-avsha/vllm/tree/image-token-pruning). This repository holds the code around it:

- clients that measure click accuracy and serving throughput against a vLLM server,
- scripts that start the server for each condition and run the clients,
- scripts that build the paper's tables and figures from the results.

## Setup

Install vLLM from the pruning branch. With `VLLM_USE_PRECOMPILED=1`, pip reuses the compiled parts of a prebuilt vLLM wheel and compiles nothing.

```bash
git clone -b image-token-pruning https://github.com/h-avsha/vllm
cd vllm && VLLM_USE_PRECOMPILED=1 pip install -e .
```

The clients and the analysis scripts need only the packages in `requirements.txt`. They can live in a separate environment; the run scripts take the two through `VLLM` and `PY`.

```bash
pip install -r requirements.txt
```

## Data

`prepare_data.py` downloads ScreenSpot-v2 ([OS-Copilot/ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2)) and ScreenSpot-Pro ([likaixin/ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro)) from the Hugging Face Hub and writes the parquet files that the clients read:

```bash
python prepare_data.py --out data
```

```
data/ssv2/*.parquet
data/sspro/*.parquet
```

Each row is one item. The clients use these columns:

| Column | Content |
|---|---|
| `image` | the screenshot file's bytes |
| `instruction` | the instruction text |
| `bbox` | the target box as `[left, top, right, bottom]`, each a fraction of the image width or height |
| `data_type` | `text` or `icon` |
| `file_name` | the screenshot's file name |
| `row_id`, `bucket` | ScreenSpot-Pro only: the item id and the application, by which the summary groups accuracy |

The script reproduces the copy of the data that the paper's numbers were measured on:

- Both downloads are pinned to a revision. For ScreenSpot-v2 it is the first release (November 2024); the maintainers have since corrected 14 desktop boxes and one instruction.
- Every ScreenSpot-v2 screenshot is stored as a JPEG file of quality 75. `--release-encoding` keeps the released files, which are mostly PNG.

The paper's copy lacked one mobile item of the release (1,271 items of 1,272); the script keeps it.

### Note on the screenshot encoding

The paper does not mention that its ScreenSpot-v2 screenshots were JPEG files of quality 75. We found this after publication, when we compared our copy with the release. The encoding changes the accuracy of Holo-3.1-4B on ScreenSpot-v2:

| Screenshots | Unpruned | PéPITE | Loss |
|---|---|---|---|
| JPEG of quality 75, as in the paper | 92.8 | 92.1 to 92.2 | 0.6 to 0.7 points |
| Released files | 92.5 | 91.4 | 1.1 to 1.2 points |

Each accuracy has a 95% interval of about ±1.5 points. The difference is on the desktop screenshots: on the released files, PéPITE answers 11 or 12 fewer of the 334 desktop items correctly, and the unpruned model 4 or 5 fewer. We have not measured the other models on the released files, and we do not know why the compression changes the result. The ScreenSpot-Pro screenshots are the released ones.

## Experiments

Every run script takes a model tag and starts its own server on one GPU, which `CUDA_VISIBLE_DEVICES` selects. `run/lib.sh` lists the environment variables that the scripts read.

| Paper | Run | Tables and figures |
|---|---|---|
| Table 1: accuracy under unpruned, PéPITE, downscaling and random selection | `run/accuracy.sh <tag> unpruned\|pepite\|resc\|random` | `analysis/accuracy_tables.py results/accuracy` |
| Table of the mean signed click error on ScreenSpot-Pro | same runs as Table 1 | `analysis/accuracy_tables.py results/accuracy` |
| Figure 1a: accuracy against the pruning rate | `run/accuracy.sh <tag> rho0.1\|rho0.3\|rho0.7\|rho0.9 ssv2` | `analysis/plot_accuracy_sweep.py results/accuracy --out fig1a.pdf` |
| Figure 1b and the serving table: requests per second with 1 to 3 screenshots per request | `run/throughput.sh <tag>` | `analysis/throughput_table.py results/throughput`, `analysis/plot_throughput.py results/throughput --out fig1b.pdf` |
| Figure 2 and the agent workload table: steps per second without and with the CPU embedding cache | `run/agent_workload.sh <tag>` | `analysis/agent_table.py results/agent`, `analysis/plot_agent_throughput.py results/agent --out agent.pdf` |

For example, the two main conditions of Table 1 for one model:

```bash
export VLLM=/path/to/vllm-env/bin/vllm PY=python CUDA_VISIBLE_DEVICES=0
run/accuracy.sh holo31-4b unpruned
run/accuracy.sh holo31-4b pepite
python analysis/accuracy_tables.py results/accuracy
```

Each accuracy run writes one line per item to `<tag>_<dataset>_<condition>.jsonl` and the accuracy, its 95% interval, the share of parsed answers and the mean prompt length to `<tag>_<dataset>_<condition>.summary.json`.

The agent workload gives vLLM's multimodal processor cache 60 GB of shared memory. When the CPU embedding cache is on, vLLM leaves a `vllm_ec_*.mmap` file in `/dev/shm` after the server stops.

### Models

| Tag | Model | Evaluator |
|---|---|---|
| `holo31-4b` | `Hcompany/Holo-3.1-4B` | `eval_screenspot.py` |
| `holo31-9b` | `Hcompany/Holo-3.1-9B` | `eval_screenspot.py` |
| `uivenus-7b` | `inclusionAI/UI-Venus-Ground-7B` | `eval_grounding.py --adapter uivenus` |
| `guiowl-7b` | `mPLUG/GUI-Owl-7B` | `eval_grounding.py --adapter guiowl` |
| `jedi-3b` | `xlangai/Jedi-3B-1080p` | `eval_grounding.py --adapter jedi` |
| `uitars15-7b` | `ByteDance-Seed/UI-TARS-1.5-7B` | `eval_grounding.py --adapter uitars15` |
| `glm41v-9b` | `zai-org/GLM-4.1V-9B-Thinking` | `eval_grounding.py --adapter glm41v` |

Each evaluator sends the prompt and reads the coordinate format of its model's published grounding protocol; the docstrings in `eval_grounding.py` name the sources. A click inside the target box counts as correct, and an answer that cannot be parsed counts as a miss.

## Which implementation produced which numbers

We measured the paper's numbers with an earlier implementation of the same method, on a development build of vLLM 0.30. The serving benchmark of the paper ran on vLLM's Model Runner V1, and the agent workload on Model Runner V2. The clients in this repository are the ones that we used for the paper.

The run scripts target the current branch, where vLLM has one model runner. On that branch, at pruning rate 0.5 and on H100 GPUs, we measured:

| Model | ScreenSpot-v2, unpruned | ScreenSpot-v2, PéPITE | ScreenSpot-Pro, unpruned | ScreenSpot-Pro, PéPITE |
|---|---|---|---|---|
| Holo-3.1-4B | 92.8 | 92.2 | 66.2 | 65.7 |
| UI-TARS-1.5-7B | 90.2 | 88.9 | 43.8 | 40.3 |
| GLM-4.1V-9B | 81.4 | 78.5 | 25.6 | 24.2 |

We have not rerun the other four models, the serving benchmark or the agent workload on the current branch at full size.

## Not included

The paper's experiments in Hugging Face transformers are not here: the position schemes, directed pruning, DivPrune, the Qwen3.5 base models and the mechanism analysis of Appendix A. They need pruning modes that the vLLM branch does not offer, and therefore a second implementation of the pruning.
