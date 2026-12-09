# 40 M duo run — small_res3 + nano_ib48

Pod `debzero-40m-duo` (`rji8mjuv9uwbzw`), NVIDIA A40 at $0.59/h, created on 2026-12-01 at
17:04 UTC. Work finished on 2026-12-02 at 02:49:40 UTC (`ALL DONE`), pod deleted by
`runpod-watch` at 03:06 UTC after 10 h 01.

## Data

- 800 shards / 40 M positions (20 `test80` files from 2024-04-02, `--min-visits 100` filter),
  795 training shards + 5 validation shards (250,000 positions).
- External evaluation: 100,000 positions from tar `20240402-0017`, never used in training.

## Results

### Validation (250 k positions)

| model | epochs | best epoch | top-1 | WDL | policy loss | total loss |
|---|---|---:|---:|---:|---:|---:|
| `small_res3_40m` (0.19 M params) | 16/16 | 16 | 42.92% | 86.86% | 2.1918 | 3.2374 |
| `nano_ib48_40m` (0.11 M params) | 10/16 (early stop) | 5 | 40.87% | 84.10% | 2.2243 | 3.3387 |
| `clean_nano_ib48` (20 M reference) | 16/16 | 12 | 42.04% | 86.24% | 2.1897 | 3.2381 |

At epoch 16, `small_res3_40m` reaches 42.92% top-1 and 86.86% WDL, the same level as the
`clean_nano_ib48` reference (42.98% / 85.71%) despite an architecture twice as large.

### External evaluation (100 k positions, 20240405-0017)

| model | top-1 | WDL | CPU inference |
|---|---:|---:|---:|
| `small_res3_40m` | **43.33%** | **85.85%** | 0.46 ms/pos |
| `nano_ib48_40m` | 40.98% | 82.75% | 0.96 ms/pos |

Local check on the rebuilt shards: `small_res3` 43.57% / 85.98%, `nano_ib48` 41.43% / 83.41%
— differences below 0.5 point, due to rebuilding the external set (100,438 reads versus
100,462 on the pod).

## Cost

- Runpod billing: $4.1569 (01/12) + $1.5150 (02/12) = **$5.67**.
- Pod lifetime: 10 h 01; effective training: 4.21 h (small) + 2.82 h (nano), plus 2 h 34 of
  data preparation.

## Artifacts

In this folder:

- `small_res3_40m/` and `nano_ib48_40m/`: `best.pt`, `best_combined.pt`, `best_wdl.pt`,
  `best_policy.pt`, `last.pt`, `history.jsonl`, `ext_eval.txt`, `ext_eval_local.txt`,
  `*_40m.onnx`;
- `duo.log` (full pod log);
- `courbes_40m.png` (validation compared with the 20 M reference).

Both ONNX files are also copied to `nets/v3/` (`small_res3_40m.onnx`, `nano_ib48_40m.onnx`).
They were re-exported locally from `best.pt` with `src.train.export_onnx` (opset 17): sizes
match the pod log (0.79 and 0.48 MiB) and the `onnxruntime` check passed.

## Missing

`runpod-watch` deleted the pod before this check and its archive whitelist only covered
`best*/last.pt`: the `epoch_*.pt` files (model soup) and the two external `.npz` shards were
not retrieved. The watchdog whitelist was widened (`*.onnx`, `epoch_*.pt`, `*.txt`) for future
runs. The two external shards were rebuilt from the original Lichess tar in
`data/ext_20240405/` (100,000 positions, 99.56% acceptance) and the external evaluation was
replayed locally as a check (`ext_eval_local.txt`).

## Next

1. Equal-time matches (200 games) on the VPS against production.
2. Model soup test limited to `best.pt` + `last.pt` (the epoch checkpoints are lost).
