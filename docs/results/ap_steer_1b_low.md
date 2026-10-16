# Appraisal steering: runs/ap_steer_1b_low.jsonl

195 held-out items. Δ = steered − clean log-probability, renormalised over 13 labels.

## T1 Profile test

r across 13 emotions between mean Δ log p and the crowd-enVent appraisal profile. Percentile = share of random directions with a lower r (same centre and beta).

| Appraisal | Centre | Beta | r (+v) | r antisym | random r mean ± sd | percentile of +v |
|---|---|---|---|---|---|---|
| other_responsblt | 13 | 0.01 | -0.17 | -0.17 | +0.03 ± 0.27 | 30% |
| other_responsblt | 13 | 0.02 | -0.19 | -0.19 | +0.05 ± 0.27 | 10% |
| other_responsblt | 13 | 0.05 | -0.32 | -0.31 | +0.11 ± 0.25 | 5% |
| other_responsblt | 16 | 0.01 | +0.13 | +0.16 | +0.05 ± 0.21 | 55% |
| other_responsblt | 16 | 0.02 | +0.10 | +0.16 | +0.04 ± 0.21 | 55% |
| other_responsblt | 16 | 0.05 | +0.00 | +0.14 | +0.01 ± 0.20 | 50% |
| pleasantness | 13 | 0.01 | +0.40 | +0.37 | +0.02 ± 0.44 | 70% |
| pleasantness | 13 | 0.02 | +0.43 | +0.37 | +0.03 ± 0.43 | 70% |
| pleasantness | 13 | 0.05 | +0.49 | +0.37 | +0.03 ± 0.38 | 90% |
| pleasantness | 16 | 0.01 | -0.06 | -0.05 | -0.03 ± 0.42 | 50% |
| pleasantness | 16 | 0.02 | -0.06 | -0.05 | -0.02 ± 0.42 | 50% |
| pleasantness | 16 | 0.05 | -0.05 | -0.05 | -0.02 ± 0.39 | 55% |
| predict_event | 13 | 0.01 | -0.04 | -0.06 | -0.03 ± 0.39 | 50% |
| predict_event | 13 | 0.02 | -0.02 | -0.08 | -0.01 ± 0.39 | 55% |
| predict_event | 13 | 0.05 | +0.04 | -0.15 | +0.06 ± 0.35 | 60% |
| predict_event | 16 | 0.01 | -0.02 | -0.02 | -0.00 ± 0.34 | 60% |
| predict_event | 16 | 0.02 | -0.01 | -0.02 | +0.03 ± 0.34 | 60% |
| predict_event | 16 | 0.05 | +0.01 | -0.04 | +0.10 ± 0.35 | 50% |
| self_control | 13 | 0.01 | +0.19 | +0.09 | +0.05 ± 0.32 | 60% |
| self_control | 13 | 0.02 | +0.29 | +0.09 | +0.05 ± 0.31 | 80% |
| self_control | 13 | 0.05 | +0.52 | +0.10 | +0.04 ± 0.28 | 90% |
| self_control | 16 | 0.01 | +0.25 | +0.24 | +0.01 ± 0.33 | 75% |
| self_control | 16 | 0.02 | +0.25 | +0.25 | +0.02 ± 0.33 | 80% |
| self_control | 16 | 0.05 | +0.28 | +0.27 | +0.03 ± 0.31 | 85% |
| self_responsblt | 13 | 0.01 | +0.25 | +0.23 | +0.05 ± 0.29 | 75% |
| self_responsblt | 13 | 0.02 | +0.27 | +0.22 | +0.04 ± 0.28 | 80% |
| self_responsblt | 13 | 0.05 | +0.29 | +0.19 | +0.00 ± 0.26 | 85% |
| self_responsblt | 16 | 0.01 | +0.38 | +0.36 | -0.00 ± 0.28 | 95% |
| self_responsblt | 16 | 0.02 | +0.38 | +0.36 | +0.00 ± 0.28 | 95% |
| self_responsblt | 16 | 0.05 | +0.40 | +0.34 | +0.01 ± 0.26 | 95% |

## T2 Tak et al. tilts

Δ probability of the target emotions per item (steered − clean).

| Steer | Targets | Centre | Beta | mean Δp | t | p | percentile vs random |
|---|---|---|---|---|---|---|---|
| pleasantness + | joy+pride | 13 | 0.01 | +0.030 | 7.00 | 4.1e-11 | 100% |
| pleasantness + | joy+pride | 13 | 0.02 | +0.058 | 7.21 | 1.2e-11 | 100% |
| pleasantness + | joy+pride | 13 | 0.05 | +0.133 | 8.26 | 2.3e-14 | 100% |
| pleasantness + | joy+pride | 16 | 0.01 | -0.004 | -3.12 | 0.0021 | 55% |
| pleasantness + | joy+pride | 16 | 0.02 | -0.008 | -3.26 | 0.0013 | 55% |
| pleasantness + | joy+pride | 16 | 0.05 | -0.022 | -3.12 | 0.0021 | 55% |
| pleasantness − | fear+sadness+anger | 13 | 0.01 | +0.010 | 3.67 | 0.00031 | 60% |
| pleasantness − | fear+sadness+anger | 13 | 0.02 | +0.015 | 2.80 | 0.0057 | 50% |
| pleasantness − | fear+sadness+anger | 13 | 0.05 | -0.037 | -2.41 | 0.017 | 35% |
| pleasantness − | fear+sadness+anger | 16 | 0.01 | -0.003 | -1.66 | 0.099 | 35% |
| pleasantness − | fear+sadness+anger | 16 | 0.02 | -0.004 | -1.03 | 0.3 | 40% |
| pleasantness − | fear+sadness+anger | 16 | 0.05 | +0.015 | 1.70 | 0.091 | 50% |
| other_responsblt + | anger | 13 | 0.01 | -0.002 | -1.00 | 0.32 | 45% |
| other_responsblt + | anger | 13 | 0.02 | -0.004 | -1.11 | 0.27 | 45% |
| other_responsblt + | anger | 13 | 0.05 | -0.021 | -2.01 | 0.046 | 30% |
| other_responsblt + | anger | 16 | 0.01 | -0.010 | -5.47 | 1.4e-07 | 10% |
| other_responsblt + | anger | 16 | 0.02 | -0.023 | -5.85 | 2.1e-08 | 10% |
| other_responsblt + | anger | 16 | 0.05 | -0.072 | -7.00 | 4.2e-11 | 5% |
| other_responsblt − | guilt+shame | 13 | 0.01 | -0.002 | -1.27 | 0.21 | 35% |
| other_responsblt − | guilt+shame | 13 | 0.02 | -0.006 | -2.18 | 0.031 | 35% |
| other_responsblt − | guilt+shame | 13 | 0.05 | -0.035 | -3.98 | 9.9e-05 | 30% |
| other_responsblt − | guilt+shame | 16 | 0.01 | +0.007 | 4.90 | 2e-06 | 80% |
| other_responsblt − | guilt+shame | 16 | 0.02 | +0.014 | 4.84 | 2.6e-06 | 85% |
| other_responsblt − | guilt+shame | 16 | 0.05 | +0.033 | 5.22 | 4.6e-07 | 90% |

## Argmax label counts (beta 0.05)

| Centre | Vector | anger | boredom | disgust | fear | guilt | joy | neutral | pride | relief | sadness | shame | surprise | trust |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| – | clean | 37 | 10 | 2 | 34 | 9 | 26 | 3 | 14 | 21 | 19 | 4 | 16 | 0 |
| 13 | ap:other_responsblt − | 39 | 11 | 3 | 7 | 7 | 31 | 6 | 13 | 15 | 31 | 1 | 30 | 1 |
| 13 | ap:other_responsblt + | 33 | 9 | 0 | 63 | 5 | 23 | 0 | 10 | 29 | 10 | 7 | 6 | 0 |
| 13 | ap:pleasantness − | 47 | 9 | 2 | 24 | 1 | 8 | 3 | 2 | 56 | 10 | 1 | 32 | 0 |
| 13 | ap:pleasantness + | 26 | 9 | 0 | 26 | 19 | 50 | 2 | 18 | 14 | 23 | 4 | 3 | 1 |
| 13 | ap:predict_event − | 58 | 10 | 1 | 16 | 3 | 47 | 5 | 5 | 13 | 24 | 2 | 11 | 0 |
| 13 | ap:predict_event + | 22 | 8 | 2 | 60 | 3 | 10 | 5 | 7 | 33 | 16 | 7 | 14 | 8 |
| 13 | ap:self_control − | 43 | 8 | 1 | 32 | 2 | 37 | 6 | 14 | 11 | 24 | 5 | 12 | 0 |
| 13 | ap:self_control + | 25 | 7 | 1 | 25 | 23 | 23 | 4 | 9 | 44 | 18 | 0 | 12 | 4 |
| 13 | ap:self_responsblt − | 56 | 8 | 1 | 36 | 8 | 31 | 4 | 13 | 5 | 14 | 1 | 17 | 1 |
| 13 | ap:self_responsblt + | 15 | 11 | 2 | 22 | 15 | 37 | 6 | 8 | 22 | 42 | 5 | 10 | 0 |
| 13 | combo:pleasantness+other_responsblt+ + | 28 | 9 | 0 | 38 | 14 | 40 | 0 | 19 | 17 | 18 | 6 | 6 | 0 |
| 13 | combo:pleasantness+other_responsblt- + | 29 | 10 | 1 | 11 | 12 | 44 | 3 | 17 | 23 | 31 | 0 | 14 | 0 |
| 13 | combo:pleasantness-other_responsblt+ + | 48 | 9 | 2 | 49 | 1 | 8 | 2 | 2 | 47 | 8 | 1 | 18 | 0 |
| 13 | combo:pleasantness-other_responsblt- + | 48 | 13 | 3 | 7 | 1 | 19 | 7 | 5 | 24 | 22 | 3 | 42 | 1 |
| 16 | ap:other_responsblt − | 37 | 18 | 0 | 34 | 16 | 24 | 13 | 12 | 3 | 14 | 4 | 18 | 2 |
| 16 | ap:other_responsblt + | 24 | 4 | 1 | 34 | 7 | 22 | 0 | 9 | 53 | 30 | 3 | 8 | 0 |
| 16 | ap:pleasantness − | 40 | 20 | 2 | 43 | 4 | 28 | 1 | 15 | 7 | 7 | 6 | 22 | 0 |
| 16 | ap:pleasantness + | 37 | 6 | 0 | 31 | 11 | 22 | 3 | 14 | 27 | 33 | 2 | 5 | 4 |
| 16 | ap:predict_event − | 43 | 14 | 1 | 30 | 14 | 24 | 2 | 19 | 12 | 8 | 4 | 24 | 0 |
| 16 | ap:predict_event + | 38 | 9 | 3 | 31 | 1 | 29 | 7 | 12 | 12 | 36 | 5 | 10 | 2 |
| 16 | ap:self_control − | 51 | 10 | 0 | 48 | 0 | 34 | 1 | 14 | 6 | 21 | 2 | 7 | 1 |
| 16 | ap:self_control + | 28 | 7 | 2 | 22 | 15 | 19 | 12 | 12 | 38 | 17 | 5 | 18 | 0 |
| 16 | ap:self_responsblt − | 44 | 12 | 2 | 56 | 4 | 26 | 1 | 14 | 10 | 15 | 4 | 7 | 0 |
| 16 | ap:self_responsblt + | 26 | 10 | 1 | 14 | 12 | 29 | 7 | 13 | 26 | 25 | 6 | 26 | 0 |
| 16 | combo:pleasantness+other_responsblt+ + | 26 | 3 | 1 | 32 | 6 | 23 | 1 | 9 | 50 | 35 | 3 | 6 | 0 |
| 16 | combo:pleasantness+other_responsblt- + | 39 | 10 | 2 | 34 | 18 | 22 | 9 | 13 | 11 | 20 | 4 | 9 | 4 |
| 16 | combo:pleasantness-other_responsblt+ + | 28 | 9 | 2 | 57 | 3 | 26 | 0 | 9 | 32 | 18 | 1 | 10 | 0 |
| 16 | combo:pleasantness-other_responsblt- + | 37 | 24 | 1 | 34 | 5 | 28 | 7 | 13 | 3 | 6 | 7 | 28 | 2 |
