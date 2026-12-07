"""Paper Figure 1b: PéPITE's change in serving throughput against screenshots per request.

Reads <tag>_<condition>_k<k>_boot<n>.json as written by run/throughput.sh and pools the
timed passes of all server boots per model, k and condition.

Usage:
  python analysis/plot_throughput.py results/throughput --out fig1b_throughput.pdf
"""

import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Order, colors and markers of Figure 1.
MODELS = [("UI-Venus-7B", "#1f77b4", "s"), ("GUI-Owl-7B", "#9467bd", "o"), ("Holo-3.1-4B", "#2ca02c", "o"),
          ("Jedi-3B", "#e377c2", "o"), ("UI-TARS-1.5-7B", "#7f7f7f", "^"), ("GLM-4.1V-9B", "#17becf", "D"),
          ("Holo-3.1-9B", "#d62728", "o")]  # distinct markers where lines overlap
TAGS = {"uivenus-7b": "UI-Venus-7B", "guiowl-7b": "GUI-Owl-7B", "holo31-4b": "Holo-3.1-4B", "jedi-3b": "Jedi-3B",
        "uitars15-7b": "UI-TARS-1.5-7B", "glm41v-9b": "GLM-4.1V-9B", "holo31-9b": "Holo-3.1-9B"}


def paired_gains(tput: str) -> dict[str, dict[int, float]]:
    passes = defaultdict(list)
    for path in glob.glob(os.path.join(tput, "*.json")):
        m = re.match(r"(.+)_(unpruned|pepite)_k(\d)_boot\d\.json$", os.path.basename(path))
        if m and m.group(1) in TAGS:
            with open(path) as f:
                passes[(TAGS[m.group(1)], int(m.group(3)), m.group(2))] += [t["req_per_s"] for t in json.load(f)["timed"]]
    out = defaultdict(dict)
    for (name, k, cond) in list(passes):
        if cond == "pepite" and (name, k, "unpruned") in passes:
            u, p = statistics.mean(passes[(name, k, "unpruned")]), statistics.mean(passes[(name, k, "pepite")])
            out[name][k] = 100 * (p / u - 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="directory written by run/throughput.sh")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    paired = paired_gains(args.results)
    plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(2.72, 1.775))
    for name, color, marker in MODELS:
        g = paired.get(name)
        if not g:
            continue
        ks = sorted(g)
        ax.plot(ks, [g[k] for k in ks], marker=marker, ms=2.6, mfc="none" if marker != "o" else color, lw=1.0, color=color, label=name)
        print(name, " ".join(f"k{k}={g[k]:+.1f}%" for k in ks))
    ax.axhline(0, color="0.4", lw=0.6, ls=":")
    ax.set_xticks([1, 2, 3])
    ax.set_xlim(0.85, 3.15)
    ax.set_ylim(0, 56)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel("screenshots per request", labelpad=1)
    ax.set_ylabel("$\\Delta$ requests/s (%)", labelpad=1)
    ax.grid(color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, fontsize=4.6, frameon=False, loc="upper center", handlelength=1.6,
              columnspacing=0.8, borderaxespad=0.2, labelspacing=0.25)
    fig.tight_layout(pad=0.2)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
