# Frozen results (Milestone III)

Frozen Thu Dec 10, 2026. After this, runs change only to fix a bug, and every change is logged here.
Model llama3.1:8b via Ollama (digest 46e0c10c…), prompt panel-v2, seed 1 unless noted.
R0/R1/R2 ran on commit 677dd0d. S1 and S2 ran on 2ce5e28, which differs from 677dd0d only in
scripts/make_figures.py and its tests (agent and evaluation code unchanged).

| Run | Stage | Status | Commit | Episodes | Systems | Records | Time (UTC) |
|---|---|---|---|---|---|---|---|
| r0-faith | faithfulness | ok | 677dd0d | 2 | panel, single_agent |  | 2026-12-10T03:26 → 2026-12-10T03:35 |
| r0-smoke | agents | ok | 677dd0d | 2 | panel, single_agent, majority_vote | 6 records | 2026-12-10T03:25 → 2026-12-10T03:26 |
| r1-main | agents | ok | 677dd0d | 33 | panel, single_agent, majority_vote | 99 records | 2026-12-10T03:35 → 2026-12-10T03:45 |
| r2-faith | faithfulness | ok | 677dd0d | 33 | panel, single_agent |  | 2026-12-10T03:45 → 2026-12-10T06:03 |
| s1-mv-diverse | agents | ok | 2ce5e28 | 33 | majority_vote | 33 records | 2026-12-10T06:04 → 2026-12-10T06:09 |
| s2-seed2 | agents | ok | 2ce5e28 | 33 | panel, single_agent | 66 records | 2026-12-10T06:09 → 2026-12-10T06:16 |
| s2-seed3 | agents | ok | 2ce5e28 | 33 | panel, single_agent | 66 records | 2026-12-10T06:16 → 2026-12-10T06:23 |

- r1-main: main 33-episode run (panel, single agent, majority vote at 0.3/0.3/0.3)
- r2-faith: faithfulness on r1-main (saved + scrubbed removal, 3 repeats, 5-run noise floor); 0 redecide fallbacks
- s1-mv-diverse: majority vote with voters at 0.3/0.7/1.0
- s2-seed2, s2-seed3: panel and single agent at seeds 2 and 3 (robustness)
- r0-smoke, r0-faith: 2-episode smoke test before the freeze
