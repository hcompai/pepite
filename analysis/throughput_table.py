"""Summarize the serving benchmark (run/throughput.sh).

For each model, screenshots per request k and condition, pools the timed passes
of every server boot (mean and sample std of requests/s), and reports PéPITE's
gain over unpruned, overall and per boot (each boot's two conditions replay the
same requests).

Usage:
  python analysis/throughput_table.py results/throughput
"""

import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict


def main():
    root = sys.argv[1]
    runs = defaultdict(dict)  # (model, k, cond) -> boot -> [req/s per timed pass]
    for path in glob.glob(os.path.join(root, "*.json")):
        m = re.match(r"(.+)_(unpruned|pepite)_k(\d)_boot(\d)\.json$", os.path.basename(path))
        model, cond, k, boot = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        with open(path) as f:
            runs[(model, k, cond)][boot] = [t["req_per_s"] for t in json.load(f)["timed"]]
    print("| Model | k | Unpruned req/s | PéPITE req/s | Gain | Gain per boot |")
    print("|---|---|---|---|---|---|")
    for model, k in sorted({(m, k) for m, k, _ in runs}):
        u, p = runs[(model, k, "unpruned")], runs[(model, k, "pepite")]
        pu, pp = [x for b in u.values() for x in b], [x for b in p.values() for x in b]
        mu, mp = statistics.mean(pu), statistics.mean(pp)
        per_boot = ", ".join(f"{100 * (statistics.mean(p[b]) / statistics.mean(u[b]) - 1):+.0f}%" for b in sorted(u))
        print(f"| {model} | {k} | {mu:.2f} ± {statistics.stdev(pu):.2f} | {mp:.2f} ± {statistics.stdev(pp):.2f} "
              f"| {100 * (mp / mu - 1):+.0f}% | {per_boot} |")


if __name__ == "__main__":
    main()
