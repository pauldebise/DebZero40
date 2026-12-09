# Report — `small` tier, 2–3 December 2026

## One-line result

`small_res8_64`, trained on 20 M positions for 24 epochs, reaches **48.94% top-1 and 87.77%
WDL on 100,000 unseen positions**, against 43.75% / 85.7% for `nano_ib48` in production. It
costs **1.26 ms per position** (553 nps) versus 0.43 ms (1,017 nps): actual strength had to be
settled by an equal-time match.

## Timeline

1. **Diagnosis** — `small_res3` plateaued at the `nano` level despite 40 M positions.
   Probable cause: single-channel value head, global context placed at the end of the trunk.
2. **Tuning** (5 M × 4 epochs, 6 runs) — recipe retained: `lr 3e-3`, `wdl_weight 1.0`,
   0.5-epoch warmup, AdamW without decay on biases/BatchNorm. 40.29% / 83.60%.
   Measured structural gain: **+2.0 pt top-1 and +6.0 pt WDL** (v1 control: 38.28% / 77.75%).
3. **Screening** (10 M × 4 epochs, 6 architectures) — `res8_64` 43.69%, `res6_64` 43.03%,
   `res6_56` 42.43%, `res5_64` 42.39%, `ib6_64` 40.64%, `nano_ib48` 38.71%.
   Second seed: `res8` 42.42%, `res6` 42.02% → the gap (0.53 pt) remains below seed noise
   (1.0–1.3 pt); `res8_64` retained for its capacity at a long budget.
4. **Final run** (20 M × 24 epochs, RTX 2000 Ada) — 47.53% validation top-1 at the last
   epoch, WDL 88.13%, curve still rising. The training and validation curves stay together:
   no overfitting.
5. **External evaluation** — 100,000 positions from an unused tar (20240405): 48.94% / 87.77%.
   2.68 MB ONNX verified at 50.06% on 5,000 positions.

## Budget

| Item | Cost |
| :--- | ---: |
| Tuning + screening (A40, 4 h 35) | $2.70 |
| Two pods created without SSH port | $0.13 |
| Final run (RTX 2000 Ada, 5 h 46) | $1.39 |
| ONNX export pod | $0.05 |
| **Total** | **$4.27** |
| Remaining balance | $1.01 |

## Cost lesson

The RTX 2000 Ada ($0.24/h) sustains **21,860 positions/s** versus 31,000 on the A40 ($0.59/h),
i.e. **42% cheaper per position**. For these sub-million-parameter networks, the high-end GPU
is a bad buy: throughput follows model size, not the card.

## Files

- `1_run_final.png` — 24-epoch curves.
- `2_tuning.png` — the six tuning configurations.
- `3_criblage.png` — the six architectures, two seeds for the finalists.
- `4_compromis.png` — strength versus latency.
- `history.jsonl` — raw curves.
- `../run_small_res8_64/` — `best.pt`, `last.pt`, ONNX, training log.
