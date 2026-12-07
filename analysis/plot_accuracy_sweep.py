"""Paper Figure 1a: ScreenSpot-v2 accuracy against the pruning ratio rho, seven models.

Data as in accuracy_tables.py; rho 0 is the unpruned model and rho 0.5 the PéPITE column of Table 1.

Usage:
  python analysis/plot_accuracy_sweep.py results/accuracy --out fig1a_accuracy_vs_rho.pdf
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from accuracy_tables import MODELS, RHOS, accuracy  # noqa: E402
from plot_throughput import MODELS as STYLE  # noqa: E402  same colors and markers as Figure 1b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="directory written by run/accuracy.sh")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tags = dict(MODELS)
    plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(2.72, 1.775))
    for name, color, marker in STYLE:
        tag = tags[name]
        pts = {0.0: accuracy(args.results, tag, "ssv2", "unpruned"), 0.5: accuracy(args.results, tag, "ssv2", "pepite")}
        pts.update({r: accuracy(args.results, tag, "ssv2", f"pepite_rho{r}") for r in RHOS})
        xs = sorted(r for r, v in pts.items() if v is not None)
        ax.plot(xs, [pts[r] for r in xs], marker=marker, ms=2.6, mfc="none" if marker != "o" else color, lw=1.0,
                color=color, label=name)
        print(name, " ".join(f"{r}:{pts[r]:.1f}" for r in xs))
    ax.axvline(0.5, color="0.4", lw=0.6, ls=":")
    ax.text(0.515, 3, "$\\rho=0.5$", fontsize=5.5, color="0.4", va="bottom")
    ax.set_xticks([0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_xlim(-0.02, 0.92)
    ax.set_ylim(0, 100)
    ax.set_xlabel("pruning ratio $\\rho$", labelpad=1)
    ax.set_ylabel("ScreenSpot-v2 accuracy (%)", labelpad=1)
    ax.grid(color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, fontsize=4.6, frameon=False, loc="lower left", handlelength=1.6,
              columnspacing=0.8, borderaxespad=0.3, labelspacing=0.25)
    fig.tight_layout(pad=0.2)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
