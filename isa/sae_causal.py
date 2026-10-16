"""Causal tests of labelled Gemma Scope 2 features (docs/features_L13.md, docs/features_L17.md).

The feature files show only what makes a feature fire. Here we test whether the model *uses* a feature when it
labels emotions, with the emotion-labelling setup of the appraisal-steering replication (Tak et al. prompt,
crowd-enVent held-out texts, 13 emotion labels read from next-token probabilities).

Two interventions at the SAE's own layer:
  push    add beta * mean_last_token_norm * unit(W_dec[f]) to the last token (as in the appraisal steering)
  ablate  at every position, remove the feature's reconstruction: h <- h - a_f(h) * W_dec[f]
          (a_f from the SAE encoder on the unmodified h)
Null: random SAE features from the same layer, chosen among features active on these texts (so ablation
removes something), pushed and ablated identically. Predictions are fixed in PREDICTIONS before any run.
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import torch

from isa.appraisal_steer import LABELS, steered_batch

# Written 16 Oct 2026 ~15:30 UTC, before any causal run. Labels come from the feature files (15 Oct).
# push: emotions predicted to RISE when the feature is pushed. ablate_on/ablate_drop: on items whose true label
# is in ablate_on, ablating the feature should LOWER p(ablate_drop) more than ablating random features does.
PREDICTIONS = {
    (17, 687):  {"label": "salient alarm or sound (threat side)", "push": ["fear", "surprise"],
                 "ablate_on": ["fear"], "ablate_drop": ["fear"]},
    (17, 1804): {"label": "rising anticipation", "push": ["fear", "surprise"],
                 "ablate_on": ["fear", "surprise"], "ablate_drop": ["fear", "surprise"]},
    (13, 743):  {"label": "purposeful or chosen activity (challenge side)", "push": ["pride", "joy"],
                 "ablate_on": ["pride", "joy"], "ablate_drop": ["pride", "joy"]},
    (13, 1983): {"label": "voluntary challenge (challenge side)", "push": ["pride", "joy"],
                 "ablate_on": ["pride", "joy"], "ablate_drop": ["pride", "joy"]},
    (17, 309):  {"label": "stakes or desire", "push": ["fear"], "ablate_on": ["fear"], "ablate_drop": ["fear"]},
    # controls we expect to do nothing emotion-specific
    (17, 125):  {"label": "second-person body report (fires for tense and calm)", "push": [], "ablate_on": [], "ablate_drop": []},
    (13, 278):  {"label": "dense, positional or syntactic", "push": [], "ablate_on": [], "ablate_drop": []},
}


class SAEHandle:
    """Minimal wrapper: encode (n, d) -> (n, F) and decoder rows, on CPU float32."""
    def __init__(self, sae):
        self.sae = sae.eval()
        self.W_dec = sae.W_dec.detach().float().cpu()      # (F, d)

    @torch.no_grad()
    def encode(self, h):
        return self.sae.encode(h.float().cpu())


def load_sae(release, sae_id):
    from sae_lens import SAE
    s = SAE.from_pretrained(release, sae_id, device="cpu")
    s = s[0] if isinstance(s, tuple) else s
    return SAEHandle(s)


@torch.no_grad()
def feature_mass(st, sae: SAEHandle, layer, texts):
    """Summed activation of every feature over all tokens of the given prompts (for choosing random controls)."""
    tot = None
    for t in texts:
        ids = st.ids(t)
        store = {}
        h = st.lm.layers[layer].register_forward_hook(lambda m, i, o: store.__setitem__("h", st.lm._hidden(o)[0]))
        try:
            st.model(ids)
        finally:
            h.remove()
        a = sae.encode(store["h"]).sum(0)
        tot = a if tot is None else tot + a
    return tot


@torch.no_grad()
def ablated_lp(st, sae: SAEHandle, layer, ids, feats):
    """Label log-probs with each feature in `feats` ablated at every position (one forward pass per feature)."""
    out = []
    for f in feats:
        w = sae.W_dec[f].to(st.lm.device, st.lm.dtype)

        def hook(m, i, o, f=f, w=w):
            h = st.lm._hidden(o)
            a = sae.encode(h[0])[:, f].to(st.lm.device, st.lm.dtype)       # (seq,)
            return st.lm._replace(o, h - a[None, :, None] * w)
        hd = st.lm.layers[layer].register_forward_hook(hook)
        try:
            lo = st.model(ids).logits[0, -1].float()
        finally:
            hd.remove()
        out.append(torch.log_softmax(lo, -1)[st.label_ids].cpu().numpy())
    return np.stack(out)


def run(st, saes, norms, items, texts, labels, betas, n_random, out_path, seed=0, log=print):
    """saes: {layer: SAEHandle}. Writes one row per (item, layer, feature, kind, beta)."""
    rng = random.Random(seed)
    targets = {}
    for (L, f) in PREDICTIONS:
        targets.setdefault(L, []).append(f)
    rand = {}
    for L, sae in saes.items():
        log(f"layer {L}: measuring feature activity on {min(60, len(texts))} texts to pick random controls")
        mass = feature_mass(st, sae, L, texts[:60])
        active = [int(i) for i in torch.argsort(mass, descending=True)[:2000] if int(i) not in targets[L] and mass[int(i)] > 0]
        rand[L] = rng.sample(active, n_random)
    json.dump({str(L): v for L, v in rand.items()}, open(str(out_path) + ".random_features.json", "w"))
    done = set()
    try:
        done = {json.loads(l)["item"] for l in open(out_path)}
    except FileNotFoundError:
        pass
    t0, k = time.time(), 0
    with open(out_path, "a") as fo:
        for item, text, lab in zip(items, texts, labels):
            if item in done:
                continue
            rows = []
            ids, cache = st.prefix(text)
            base = steered_batch(st, ids, cache, [{}])[0]
            rows.append({"item": item, "label": lab, "layer": None, "feature": None, "kind": "clean", "beta": 0.0, "lp": base})
            for L, sae in saes.items():
                feats = [("target", f) for f in targets[L]] + [("random", f) for f in rand[L]]
                specs = [(kind, f, b, {L: b * float(norms[L]) * sae.W_dec[f] / sae.W_dec[f].norm()}) for kind, f in feats for b in betas]
                lps = steered_batch(st, ids, cache, [s[3] for s in specs])
                rows += [{"item": item, "label": lab, "layer": L, "feature": f, "kind": f"push_{kind}", "beta": b, "lp": lp}
                         for (kind, f, b, _), lp in zip(specs, lps)]
                abl = ablated_lp(st, sae, L, ids, [f for _, f in feats])
                rows += [{"item": item, "label": lab, "layer": L, "feature": f, "kind": f"ablate_{kind}", "beta": 0.0, "lp": lp}
                         for (kind, f), lp in zip(feats, abl)]
            for r in rows:
                r["lp"] = [round(float(x), 4) for x in r["lp"]]
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            k += 1
            if k % 5 == 0:
                rate = (time.time() - t0) / k
                log(f"[{k}/{len(items) - len(done)}] {rate:.1f} s/item | ETA {rate * (len(items) - len(done) - k) / 60:.0f} min")
