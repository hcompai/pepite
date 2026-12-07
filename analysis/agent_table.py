"""Agent workload table: steps/s with and without the CPU embedding cache.

Reads <tag>_<condition>[_ec]_boot<n>.json as written by run/agent_workload.sh, pools the timed
passes of all boots per condition, and prints a markdown summary and the LaTeX rows of the
paper's table.

Usage:
  python analysis/agent_table.py results/agent
"""

import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

ORDER = [("holo31-4b", "Holo-3.1-4B"), ("holo31-9b", "Holo-3.1-9B"), ("uivenus-7b", "UI-Venus-7B"),
         ("guiowl-7b", "GUI-Owl-7B"), ("jedi-3b", "Jedi-3B"), ("uitars15-7b", "UI-TARS-1.5-7B"),
         ("glm41v-9b", "GLM-4.1V-9B")]


def load(root):
    runs = defaultdict(dict)  # (tag, condition) -> boot -> timed passes
    for path in glob.glob(os.path.join(root, "*.json")):
        m = re.match(r"(.+)_(unpruned|pepite)(_ec)?_boot(\d)\.json$", os.path.basename(path))
        with open(path) as f:
            runs[(m.group(1), m.group(2) + (m.group(3) or ""))][int(m.group(4))] = json.load(f)["timed"]
    return runs


def main():
    runs = load(sys.argv[1])
    conds = ("unpruned", "pepite", "unpruned_ec", "pepite_ec")
    md, tex = [], []
    for tag, name in ORDER:
        r = {}
        for cond in conds:
            if (tag, cond) in runs:
                passes = [t for b in sorted(runs[(tag, cond)]) for t in runs[(tag, cond)][b]]
                r[cond] = (statistics.mean(t["steps_per_s"] for t in passes), len(runs[(tag, cond)]),
                          statistics.mean(t["latency_p50_s"] for t in passes))
        if not r:
            continue
        g = lambda a, b: 100 * (r[a][0] / r[b][0] - 1) if a in r and b in r else None  # noqa: E731
        cell = lambda a: f"{r[a][0]:.2f}" if a in r else "--"  # noqa: E731
        pct = lambda v: "--" if v is None else f"{v:+.0f}\\%"  # noqa: E731
        md.append(f"| {name} | " + " | ".join(f"{r[a][0]:.2f} ({r[a][1]} boots)" if a in r else "pending" for a in conds)
                  + " | " + " | ".join("pending" if v is None else f"{v:+.0f}%" for v in
                                       (g("pepite", "unpruned"), g("pepite_ec", "unpruned_ec"), g("pepite_ec", "unpruned"))) + " |")
        tex.append(f"    {name:<14} & " + " & ".join([cell("unpruned"), cell("pepite"), pct(g("pepite", "unpruned")),
                                                      cell("unpruned_ec"), cell("pepite_ec"), pct(g("pepite_ec", "unpruned_ec")),
                                                      pct(g("pepite_ec", "unpruned"))]) + r" \\")
    print("| Model | Unpruned | PéPITE | Unpruned + cache | PéPITE + cache | PéPITE gain, no cache | PéPITE gain, cache | Both vs baseline |")
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(md))
    print()
    print("\n".join(tex))


if __name__ == "__main__":
    main()
