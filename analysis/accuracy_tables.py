"""Paper accuracy numbers from raw per-item results: the rows of Table 1, the rows of the
click error table, the data of Figure 1a and the derived claims quoted in the text.

Reads <tag>_<dataset>_<condition>.{jsonl,summary.json} as written by run/accuracy.sh
(eval_screenspot.py for Holo-3.1, eval_grounding.py for the other models). Conditions at
rho 0.5: unpruned, PéPITE, downscaling by 1/sqrt(2) per side (resc) and random pruning;
Figure 1a adds PéPITE at rho 0.1, 0.3, 0.7 and 0.9 on ScreenSpot-v2.

Usage:
  python analysis/accuracy_tables.py results/accuracy [--json accuracy.json]
"""

import argparse
import json
import os
import statistics

# Table 1 order: (name in the paper, file tag).
MODELS = [("UI-Venus-7B", "uivenus-7b"), ("GUI-Owl-7B", "guiowl-7b"), ("Holo-3.1-4B", "holo31-4b"),
          ("Jedi-3B", "jedi-3b"), ("Holo-3.1-9B", "holo31-9b"), ("UI-TARS-1.5-7B", "uitars15-7b"),
          ("GLM-4.1V-9B", "glm41v-9b")]
CONDS = ("unpruned", "pepite", "resc", "random")
RHOS = (0.1, 0.3, 0.7, 0.9)
FAILING = ("Holo-3.1-9B", "Jedi-3B")


def accuracy(results, tag, ds, cond):
    p = os.path.join(results, f"{tag}_{ds}_{cond}.summary.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)["accuracy"]


def direction(results, tag, cond):
    """Mean predicted minus true x (% width) over left- and right-half targets, and mean y error, ScreenSpot-Pro."""
    p = os.path.join(results, f"{tag}_sspro_{cond}.jsonl")
    if not os.path.exists(p):
        return None
    left, right, dy = [], [], []
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            if not r.get("xy"):
                continue
            l, t, rr, b = r["bbox"]
            cx, cy = (l + rr) / 2, (t + b) / 2
            (left if cx < 0.5 else right).append(100 * (r["xy"][0] - cx))
            dy.append(100 * (r["xy"][1] - cy))
    return statistics.mean(left), statistics.mean(right), statistics.mean(dy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="directory written by run/accuracy.sh")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    res = args.results
    acc = {name: {ds: {c: accuracy(res, tag, ds, c) for c in CONDS} for ds in ("ssv2", "sspro")}
           for name, tag in MODELS}
    sweep = {name: {**{0.0: acc[name]["ssv2"]["unpruned"], 0.5: acc[name]["ssv2"]["pepite"]},
                    **{r: accuracy(res, tag, "ssv2", f"pepite_rho{r}") for r in RHOS}} for name, tag in MODELS}

    print("Table 1 rows:")
    f = lambda v: "--" if v is None else f"{v:.1f}"  # noqa: E731
    for name, tag in MODELS:
        cells = [f(acc[name][ds][c]) for ds in ("ssv2", "sspro") for c in CONDS]
        print(f"    {name:<22} & " + " & ".join(cells) + r" \\")

    print("\nMean signed click error rows (ScreenSpot-Pro, PéPITE with unpruned in parentheses):")
    s = lambda v: f"${v:+.1f}$".replace("+", "+").replace("-", "-")  # noqa: E731
    for name, tag in MODELS:
        if name not in ("Holo-3.1-4B", "Jedi-3B", "Holo-3.1-9B"):
            continue
        p, u = direction(res, tag, "pepite"), direction(res, tag, "unpruned")
        if p and u:
            print(f"      {name:<12} & " + " & ".join(f"{s(a)} ({s(b)})" for a, b in zip(p, u)) + r" \\")

    print("\nFigure 1a (ScreenSpot-v2 accuracy by rho):")
    for name in sweep:
        print(f"  {name:<15}", "  ".join(f"{r}:{f(v)}" for r, v in sorted(sweep[name].items())))

    print("\nDerived claims:")
    loss = lambda n, ds, c: None if None in (acc[n][ds]["unpruned"], acc[n][ds][c]) else acc[n][ds]["unpruned"] - acc[n][ds][c]  # noqa: E731
    tolerant = [n for n, _ in MODELS if n not in FAILING]
    for ds in ("ssv2", "sspro"):
        ls = {n: loss(n, ds, "pepite") for n in tolerant}
        print(f"  {ds}: PéPITE loss of the five tolerant models:", {n: f(v) for n, v in ls.items()},
              "max", f(max((v for v in ls.values() if v is not None), default=None)))
    for n in FAILING:
        print(f"  {n}: loss v2 {f(loss(n, 'ssv2', 'pepite'))}, Pro {f(loss(n, 'sspro', 'pepite'))}")
    six = [n for n, _ in MODELS if n != "Holo-3.1-9B"]
    for c in ("resc", "pepite"):
        v = [loss(n, "ssv2", c) for n in six]
        print(f"  ssv2 median loss under {c} (all but Holo-3.1-9B):", f(statistics.median(x for x in v if x is not None)) if None not in v else "pending")
    wins = [(n, acc[n]["sspro"]["pepite"], acc[n]["sspro"]["resc"]) for n in six]
    print("  Pro, PéPITE > downscaling:", sum(1 for _, p, r in wins if None not in (p, r) and p > r), "of", len(six),
          [(n, f(p), f(r)) for n, p, r in wins])
    comps = [(n, ds, acc[n][ds]["random"], acc[n][ds]["pepite"]) for n, _ in MODELS for ds in ("ssv2", "sspro")]
    done = [c for c in comps if None not in c[2:]]
    print(f"  random < PéPITE in {sum(1 for c in done if c[2] < c[3])} of {len(done)} comparisons;",
          "exceptions:", [(n, ds, f(r), f(p)) for n, ds, r, p in done if r >= p])
    within = [n for n in sweep if None not in (sweep[n][0.0], sweep[n][0.3]) and sweep[n][0.0] - sweep[n][0.3] <= 2]
    print(f"  rho 0.3 within 2 points of unpruned: {len(within)} {within}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump({"acc": acc, "sweep": {n: {str(r): v for r, v in d.items()} for n, d in sweep.items()}}, fh, indent=1)


if __name__ == "__main__":
    main()
