"""Causal tests of labelled Gemma Scope 2 features: push and ablate, against random features. See isa/sae_causal.py.

  python scripts/16_sae_causal.py --model_id <1b> --ap_dir artifacts/ap_steer_1b --name sae_causal_1b --per_emotion 8
Uses the held-out crowd-enVent items and last-token norms from the appraisal-steering run (--ap_dir).
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from isa import provenance
from isa.cli import parser, config
from isa.model import LM
from isa.appraisal_steer import Steerer, load_corpus
from isa.sae_causal import load_sae, run, PREDICTIONS

ap = parser(__doc__)
ap.add_argument("--corpus", default="data/crowd-enVent/corpus/crowd-enVent_generation.tsv")
ap.add_argument("--ap_dir", default="artifacts/ap_steer_1b")
ap.add_argument("--name", default="sae_causal_1b")
ap.add_argument("--per_emotion", type=int, default=8)
ap.add_argument("--betas", default="0.02,0.05")
ap.add_argument("--n_random", type=int, default=30)
ap.add_argument("--sae_release", default="gemma-scope-2-1b-it-res")
ap.add_argument("--sae_id", default="layer_{layer}_width_16k_l0_medium")
args = ap.parse_args()
cfg = config(args)

ev_ids = {int(k): v for k, v in json.load(open(Path(args.ap_dir) / "eval_items.json")).items()}
d = load_corpus(args.corpus, seed=0)
d = d[d["text_id"].isin(ev_ids)].groupby("label", group_keys=False).head(args.per_emotion)
norms = np.load(Path(args.ap_dir) / "directions.npz")["norms"]
print(f"{len(d)} items; predictions: {len(PREDICTIONS)} features")

lm = LM(cfg.model_id, cfg.device, cfg.dtype)
st = Steerer(lm)
layers = sorted({L for L, _ in PREDICTIONS})
saes = {L: load_sae(args.sae_release, args.sae_id.format(layer=L)) for L in layers}
out = Path(cfg.run_dir) / f"{args.name}.jsonl"
run(st, saes, norms, [int(x) for x in d["text_id"]], list(d["text"]), list(d["label"]),
    [float(b) for b in args.betas.split(",")], args.n_random, out)
provenance.record(out, cfg, device=lm.device, data={"corpus": Path(args.corpus)},
                  results={"items": int(len(d)), "layers": layers, "betas": args.betas, "n_random": args.n_random,
                           "sae": f"{args.sae_release}/{args.sae_id}",
                           "predictions": {f"L{L}#{f}": v for (L, f), v in PREDICTIONS.items()}})
