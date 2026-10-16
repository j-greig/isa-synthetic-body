# Run ledger

50 scripted runs, built from `logs/runs_*.jsonl` by `scripts/18_run_ledger.py`. Times are UTC. A resumed run shows only its last segment. '+edits' means the working tree had uncommitted changes when the run started (the diff hash is in the log).

| Start (UTC) | Machine | Script | Output | Model | Commit | Wall time |
|---|---|---|---|---|---|---|
| 15 Oct 18:49 | Mac M1 (Zilla's) | `00_check_env.py` | `logs/env_check` | gemma-3-1b-it | `3690de6 +edits` | 0 min |
| 15 Oct 18:49 | Mac M1 (Zilla's) | `02_train_probes.py` | `artifacts/probes` | gemma-3-1b-it | `3690de6 +edits` | 3 min |
| 15 Oct 18:53 | Mac M1 (Zilla's) | `02b_validate_probes.py` | `artifacts/probes/heldout_report.json` | gemma-3-1b-it | `4642563` | 1 min |
| 15 Oct 18:53 | Mac M1 (Zilla's) | `02c_train_appraisal.py` | `artifacts/appraisal` | gemma-3-1b-it | `c3989a7` | 12 min |
| 15 Oct 19:05 | Mac M1 (Zilla's) | `01_explore_features.py` | `artifacts/features/L13` | gemma-3-1b-it | `c3989a7` | 0 min |
| 15 Oct 19:06 | Mac M1 (Zilla's) | `01_explore_features.py` | `artifacts/features/L17` | gemma-3-1b-it | `c3989a7` | 0 min |
| 15 Oct 19:06 | Mac M1 (Zilla's) | `01b_label_features.py` | `docs/features_L13.md` | gemma-3-1b-it | `c3989a7` | 2 min |
| 15 Oct 19:08 | Mac M1 (Zilla's) | `01b_label_features.py` | `docs/features_L17.md` | gemma-3-1b-it | `c3989a7` | 2 min |
| 15 Oct 19:10 | Mac M1 (Zilla's) | `04_run.py` | `runs/quick.jsonl` | gemma-3-1b-it | `a14f130` | 20 min |
| 15 Oct 19:30 | Mac M1 (Zilla's) | `05_analyse.py` | `artifacts/analysis_quick` | gemma-3-1b-it | `a14f130` | 0 min |
| 15 Oct 20:38 | Claude cloud sandbox | `06_decode_body.py` | `/tmp/claude-0/emb_interim` | – | `49b44f1` | 0 min |
| 15 Oct 20:39 | Claude cloud sandbox | `06_decode_body.py` | `/tmp/claude-0/emb_interim` | – | `49b44f1 +edits` | 0 min |
| 15 Oct 20:39 | Claude cloud sandbox | `06_decode_body.py` | `artifacts/embodied_analysis` | – | `49b44f1 +edits` | 0 min |
| 15 Oct 21:00 | Claude cloud sandbox | `06_decode_body.py` | `/tmp/claude-0/v2_interim` | – | `b2535b4` | 0 min |
| 15 Oct 22:28 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_v2.jsonl` | gemma-3-1b-it | `9e145e7` | 40 min |
| 15 Oct 23:08 | Claude cloud sandbox | `06_decode_body.py` | `artifacts/embodied_v2_analysis` | – | `d88adf2 +edits` | 0 min |
| 15 Oct 23:26 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_v2.jsonl` | gemma-3-1b-it | `213a553` | 0 min |
| 15 Oct 23:26 | Claude cloud sandbox | `06_decode_body.py` | `artifacts/embodied_v2_analysis` | – | `5ab1567 +edits` | 0 min |
| 16 Oct 00:25 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_rep.jsonl` | gemma-3-1b-it | `fd5828c +edits` | 41 min |
| 16 Oct 01:06 | Claude cloud sandbox | `06_decode_body.py` | `artifacts/embodied_rep_analysis` | – | `fd5828c +edits` | 0 min |
| 16 Oct 01:06 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_dirs.jsonl` | gemma-3-1b-it | `fd5828c +edits` | 40 min |
| 16 Oct 01:11 | Claude cloud sandbox | `08_stats_inner.py` | `artifacts/stats_inner` | – | `fd5828c +edits` | 0 min |
| 16 Oct 01:47 | Claude cloud sandbox | `06_decode_body.py` | `artifacts/embodied_dirs_analysis` | – | `a825cfc +edits` | 0 min |
| 16 Oct 01:48 | Claude cloud sandbox | `08_stats_inner.py` | `artifacts/stats_inner` | – | `a825cfc +edits` | 0 min |
| 16 Oct 01:49 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_dose002.jsonl` | gemma-3-1b-it | `115f9d2 +edits` | 20 min |
| 16 Oct 02:10 | Claude cloud sandbox | `08_stats_inner.py` | `artifacts/stats_inner` | – | `8d48e7e +edits` | 0 min |
| 16 Oct 02:25 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_dose002.jsonl` | gemma-3-1b-it | `8d48e7e +edits` | 3 min |
| 16 Oct 02:29 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_te.jsonl` | gemma-3-1b-it | `b777062 +edits` | 24 min |
| 16 Oct 02:53 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_ts_more.jsonl` | gemma-3-1b-it | `b777062 +edits` | 39 min |
| 16 Oct 02:56 | Claude cloud sandbox | `08_stats_inner.py` | `artifacts/stats_inner` | – | `b777062 +edits` | 0 min |
| 16 Oct 03:34 | Claude cloud sandbox | `08_stats_inner.py` | `artifacts/stats_inner` | – | `f00904d +edits` | 0 min |
| 16 Oct 03:36 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_dose008.jsonl` | gemma-3-1b-it | `d78522e` | 29 min |
| 16 Oct 04:05 | Claude cloud sandbox | `08_stats_inner.py` | `artifacts/stats_inner` | – | `d78522e +edits` | 0 min |
| 16 Oct 05:11 | Claude cloud sandbox | `09_self_specificity.py` | `docs/results/self_specificity.md` | – | `16dc804` | 0 min |
| 16 Oct 05:22 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_qv3.jsonl` | gemma-3-1b-it | `66e8cbf +edits` | 79 min |
| 16 Oct 05:24 | Claude cloud sandbox | `09_self_specificity.py` | `docs/results/self_specificity.md` | – | `add94e6` | 0 min |
| 16 Oct 06:10 | Mac M1 (Zilla's) | `00_check_env.py` | `logs/env_check` | gemma-3-4b-it | `3131017` | 3 min |
| 16 Oct 06:13 | Mac M1 (Zilla's) | `02_train_probes.py` | `artifacts/probes_4b` | gemma-3-4b-it | `3131017 +edits` | 8 min |
| 16 Oct 06:41 | Claude cloud sandbox | `09_self_specificity.py` | `docs/results/self_specificity.md` | – | `3131017 +edits` | 0 min |
| 16 Oct 08:55 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_qv3.jsonl` | gemma-3-1b-it | `80733aa` | 1 min |
| 16 Oct 08:55 | Claude cloud sandbox | `09_self_specificity.py` | `docs/results/self_specificity.md` | – | `80733aa +edits` | 0 min |
| 16 Oct 09:03 | Mac M1 (Zilla's) | `07_run_embodied.py` | `runs/embodied_cal_4b.jsonl` | gemma-3-4b-it | `080d35b +edits` | 10 min |
| 16 Oct 09:13 | Mac M1 (Zilla's) | `07_run_embodied.py` | `runs/embodied_cal08_4b.jsonl` | gemma-3-4b-it | `9967a86 +edits` | 10 min |
| 16 Oct 09:23 | Mac M1 (Zilla's) | `02b_validate_probes.py` | `artifacts/probes_4b/heldout_report.json` | gemma-3-4b-it | `9967a86 +edits` | 2 min |
| 16 Oct 09:30 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_qv3.jsonl` | gemma-3-1b-it | `c04d108` | 1 min |
| 16 Oct 09:31 | Claude cloud sandbox | `09_self_specificity.py` | `docs/results/self_specificity.md` | – | `c04d108 +edits` | 0 min |
| 16 Oct 10:04 | Claude cloud sandbox | `09_self_specificity.py` | `docs/results/self_specificity.md` | – | `92921f7` | 0 min |
| 16 Oct 11:23 | Claude cloud sandbox | `07_run_embodied.py` | `runs/embodied_detect.jsonl` | gemma-3-1b-it | `6f1d0ec` | 69 min |
| 16 Oct 13:17 | Claude cloud sandbox | `14_appraisal_steer.py` | `runs/ap_steer_1b.jsonl` | gemma-3-1b-it | `6b1a68b +edits` | 34 min |
| 16 Oct 14:06 | Claude cloud sandbox | `14_appraisal_steer.py` | `runs/ap_steer_1b_low.jsonl` | gemma-3-1b-it | `07b8ada` | 17 min |

Note: the `09_self_specificity.py` row at 16 Oct 10:04 was an interim look at the 4B run; its output file was restored from git afterwards (DEVLOG 16 Oct ~10:05).
