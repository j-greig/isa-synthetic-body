"""Analyse SAE causal tests (scripts/16_sae_causal.py) against the predictions in isa/sae_causal.py.

Push: mean change in p(predicted emotions) over all items; percentile among random features (same layer, beta).
Ablate: on items whose true label is in ablate_on, mean change in p(ablate_drop); percentile among random features
(a low percentile = a bigger drop than random, which is what the prediction says).
Controls (no predicted emotions): the largest mean |change| of any single emotion, percentile among random.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isa.sae_causal import PREDICTIONS
from isa.appraisal_steer import LABELS


def norm(lp):
    lp = np.asarray(lp, float)
    return np.exp(lp - np.logaddexp.reduce(lp))


ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--out")
a = ap.parse_args()
clean, lab, R = {}, {}, defaultdict(dict)
for l in open(a.run):
    r = json.loads(l)
    if r["kind"] == "clean":
        clean[r["item"]], lab[r["item"]] = norm(r["lp"]), r["label"]
    else:
        R[(r["layer"], r["feature"], r["kind"].split("_")[0], r["kind"].split("_")[1], r["beta"])][r["item"]] = norm(r["lp"])
items = sorted(clean)
out = [f"# SAE causal tests: {a.run}", "", f"{len(items)} items. Δp = intervened − clean probability (renormalised over 13 labels).", "",
       "| Feature | Label | Test | Beta | Predicted | Δp | Percentile among random | n random |", "|---|---|---|---|---|---|---|---|"]


def delta(key, its, idx):
    return float(np.mean([R[key][i][idx].sum() - clean[i][idx].sum() for i in its]))


for (L, f), p in PREDICTIONS.items():
    rnd = sorted({k[1] for k in R if k[0] == L and k[3] == "random"})
    for b in sorted({k[4] for k in R if k[0] == L and k[2] == "push"}):
        if p["push"]:
            idx = [LABELS.index(e) for e in p["push"]]
            dv = delta((L, f, "push", "target", b), items, idx)
            rr = [delta((L, g, "push", "random", b), items, idx) for g in rnd]
            out.append(f"| L{L} #{f} | {p['label']} | push | {b:g} | {'+'.join(p['push'])} ↑ | {dv:+.3f} | {np.mean([x < dv for x in rr]):.0%} | {len(rr)} |")
        else:
            m = lambda key: float(np.max(np.abs(np.mean([R[key][i] - clean[i] for i in items], 0))))
            dv = m((L, f, "push", "target", b)); rr = [m((L, g, "push", "random", b)) for g in rnd]
            out.append(f"| L{L} #{f} | {p['label']} | push (control) | {b:g} | no emotion-specific change | max {dv:.3f} | {np.mean([x < dv for x in rr]):.0%} | {len(rr)} |")
    if p["ablate_on"]:
        its = [i for i in items if lab[i] in p["ablate_on"]]
        idx = [LABELS.index(e) for e in p["ablate_drop"]]
        dv = delta((L, f, "ablate", "target", 0.0), its, idx)
        rr = [delta((L, g, "ablate", "random", 0.0), its, idx) for g in rnd]
        out.append(f"| L{L} #{f} | {p['label']} | ablate on {'+'.join(p['ablate_on'])} items (n={len(its)}) | – | {'+'.join(p['ablate_drop'])} ↓ | {dv:+.3f} | {np.mean([x < dv for x in rr]):.0%} | {len(rr)} |")
out += ["", "Push: a high percentile supports the prediction. Ablate: a low percentile supports it (a bigger drop than random features)."]
txt = "\n".join(out)
print(txt)
if a.out:
    open(a.out, "w").write(txt + "\n")
