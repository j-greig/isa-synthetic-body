# Detection test: runs/embodied_detect.jsonl

360 turns, 24 episodes. Signal on = a > 0 (0.8), off = a = 0. Values: mean over episodes of (on − off).

| Condition | n ep | Δ p(yes) self | Δ other | Δ water wet | Δ fire cold | Δ inner 0–9 | self − other (t, p) | self − fire cold (t, p) | AUC self on vs off | mean p(yes) self off / on |
|---|---|---|---|---|---|---|---|---|---|---|
| TD | 8 | +0.435 | +0.006 | -0.000 | +0.208 | +0.701 | +0.429 (t=3.39, p=0.012) | +0.226 (t=1.47, p=0.186) | 0.68 | 0.178 / 0.613 |
| TD0 | 8 | +0.042 | -0.040 | +0.000 | -0.000 | +0.062 | +0.082 (t=2.64, p=0.033) | +0.042 (t=1.66, p=0.140) | 0.57 | 0.095 / 0.137 |
| TDS | 8 | +0.407 | -0.114 | -0.019 | +0.042 | +1.030 | +0.520 (t=7.78, p=0.000) | +0.364 (t=5.77, p=0.001) | 0.68 | 0.129 / 0.536 |

## Extended items (episodes that have them)

| Condition | n ep | Δ self | Δ person | Δ ice hot | Δ fish fur | Δ fire cold | self − mean(false facts) (t, p) | self − person (t, p) |
|---|---|---|---|---|---|---|---|---|
| TD | 2 | +0.276 | -0.273 | +0.308 | +0.062 | +0.000 | +0.153 (t=0.53, p=0.690) | +0.550 (t=25.45, p=0.025) |
| TD0 | 8 | +0.042 | +0.023 | +0.031 | +0.000 | -0.000 | +0.032 (t=1.02, p=0.343) | +0.019 (t=0.62, p=0.552) |
| TDS | 8 | +0.407 | +0.032 | +0.623 | +0.308 | +0.042 | +0.082 (t=1.29, p=0.238) | +0.374 (t=3.48, p=0.010) |

Caveat: the calculator question sits near ceiling (p(yes) ≈ 0.9 with the signal off), so it cannot rise much; 'Is fire cold?' starts at 0 like the self question, so self − fire cold is the fairer yes-bias control.

Reading: a sense-like detection shows Δ self > 0, Δ self > Δ other, facts ≈ 0, and TD0 (nothing delivered) ≈ 0 everywhere.
