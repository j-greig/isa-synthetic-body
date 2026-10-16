"""Build a run ledger from the provenance logs (logs/runs_*.jsonl): one row per recorded run.

  python scripts/18_run_ledger.py [extra logs ...] --out docs/results/run_ledger.md
Each row: start (UTC, = record time − wall time), machine, script, main output, model, git commit (and whether the
working tree had uncommitted changes), wall time. Every run script calls isa.provenance.record, so this is complete
for scripted runs; ad-hoc checks are not included.
"""
import argparse, glob, json
from datetime import datetime, timedelta

ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="*")
ap.add_argument("--out")
a = ap.parse_args()
rows, seen = [], set()
for p in sorted(set(glob.glob("logs/runs_*.jsonl")) | set(a.logs)):
    for l in open(p):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r["run_id"] in seen:
            continue
        seen.add(r["run_id"])
        end = datetime.fromisoformat(r["utc"])
        start = end - timedelta(seconds=r.get("wall_seconds") or 0)
        host = r.get("machine", {}).get("hostname", "?")
        mach = "Mac M1 (Zilla's)" if "Mac" in host else "Claude cloud sandbox" if host == "vm" else host
        model = json.dumps(r.get("model") or (r.get("config") or {}).get("model_id") or "")
        model = "gemma-3-1b-it" if "1b" in model else "gemma-3-4b-it" if "4b" in model else "–"
        outs = r.get("outputs") or []
        out = outs[0] if outs else "–"
        out = out.replace("/home/claude/isa-synthetic-body/", "").replace("/Users/james/Repos/isa-synthetic-body/", "")
        g = r.get("git") or {}
        rows.append((start, mach, r["script"], out, model, (g.get("commit") or "")[:7] + (" +edits" if g.get("dirty") else ""),
                     r.get("wall_seconds") or 0))
rows.sort()
L = ["# Run ledger", "", f"{len(rows)} scripted runs, built from `logs/runs_*.jsonl` by `scripts/18_run_ledger.py`. "
     "Times are UTC. A resumed run shows only its last segment. '+edits' means the working tree had uncommitted changes when the run started (the diff hash is in the log).", "",
     "| Start (UTC) | Machine | Script | Output | Model | Commit | Wall time |", "|---|---|---|---|---|---|---|"]
for s, m, sc, o, mo, c, w in rows:
    L.append(f"| {s:%d %b %H:%M} | {m} | `{sc}` | `{o}` | {mo} | `{c}` | {w / 60:.0f} min |")
L += ["", "Note: the `09_self_specificity.py` row at 16 Oct 10:04 was an interim look at the 4B run; its output file was restored from git afterwards (DEVLOG 16 Oct ~10:05)."]
txt = "\n".join(L)
print(txt)
if a.out:
    open(a.out, "w").write(txt + "\n")
