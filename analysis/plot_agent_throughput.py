"""Paper figure: throughput of the simulated agent workload, relative to the unpruned model
without the embedding cache, for PéPITE alone, the embedding cache alone, and both together.

Reads the results of run/agent_workload.sh as agent_table.py does: steps per second, pooled
over the timed passes of all server boots per condition.

Usage:
  python analysis/plot_agent_throughput.py results/agent --out fig_agent_throughput.pdf
"""

import argparse
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agent_table import ORDER, load  # noqa: E402

CONDS = ("unpruned", "pepite", "unpruned_ec", "pepite_ec")
BARS = [("PéPITE", "#2a78d6"), ("embedding cache", "#eb6834"), ("PéPITE + cache", "#1baf7a")]


def steps_per_s(results: str) -> dict[str, tuple[float, ...]]:
    """Model name -> mean steps/s for each of CONDS; models without all four conditions are left out."""
    runs = load(results)
    out = {}
    for tag, name in ORDER:
        if all((tag, c) in runs for c in CONDS):
            out[name] = tuple(statistics.mean(t["steps_per_s"] for boot in runs[(tag, c)].values() for t in boot)
                              for c in CONDS)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="directory written by run/agent_workload.sh")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    STEPS = steps_per_s(args.results)
    for name, v in STEPS.items():
        print(name, " ".join(f"{x:.2f}" for x in v))
    plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(2.26, 1.85))
    models = list(STEPS)
    h = 0.26
    for j, (label, color) in enumerate(BARS):
        for i, name in enumerate(models):
            base, pepite, cache, both = STEPS[name]
            ratio = (pepite, cache, both)[j] / base
            y = i + (j - 1) * (h + 0.02)
            ax.barh(y, ratio, height=h, color=color, label=label if i == 0 else None)
            if j == 2:
                ax.text(ratio + 0.03, y, f"{ratio:.2f}$\\times$", va="center", fontsize=5.6, color="0.25")
    ax.axvline(1, color="0.4", lw=0.6, ls=":")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.5)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("throughput (× unpruned, no cache)", labelpad=1)
    ax.grid(axis="x", color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=3, fontsize=5.6, frameon=False, loc="lower center", bbox_to_anchor=(0.36, 1.0),
              handlelength=0.9, columnspacing=0.6, borderaxespad=0.1)
    fig.tight_layout(pad=0.2)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
