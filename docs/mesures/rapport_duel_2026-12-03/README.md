# Equal-time match — small_res8_64 vs nano_ib48

**Date:** 3 December 2026, 07:29–09:09 UTC
**Protocol:** 200 games, 1,000 ms per move for both engines, 100 openings played twice with
colors reversed, 3 games in parallel, low priority.
**Conditions:** 4-vCPU VPS, same binary, same time, different networks.

## Result

| | nano_ib48 (reference) | small_res8_64 (candidate) |
| :--- | ---: | ---: |
| Score | 34.0% | **66.0%** (95% CI: 60.0–72.0) |
| Wins / draws / losses | 53 / 30 / 117 | **117 / 30 / 53** |
| Elo difference | — | **+115** (95% CI: +70 to +164) |
| Nodes per move (median) | 301 | 168 |
| Latency per position | 0.43 ms | 1.26 ms |

The candidate wins **while searching 1.8× fewer nodes**: at equal time, evaluation quality
more than offsets its per-position cost.

## Breakdown by color

- Candidate as White: 75 W / 9 D / 16 L → **79.5%**
- Candidate as Black: 42 W / 21 D / 37 L → **52.5%**

The 27-point gap between colors is clear: the network exploits the initiative when it has it,
but does not dominate as Black.

## Other observations

- 170 of 200 games decisive (85%), average length 110 plies (max 297).
- A single short draw — no repetition or tablebase issue.
- The confidence interval no longer includes 50% from game 23 onward.

## Figures

- `1_score_cumule.png` — cumulative score and confidence interval.
- `2_bilan.png` — wins/draws/losses and score by color.
- `3_noeuds.png` — nodes per move at equal time and depth distribution.

Raw data: `docs/mesures/duel_small_vs_nano.json`.
