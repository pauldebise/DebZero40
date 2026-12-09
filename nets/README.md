# Networks

Three generations coexist in this folder. Only v3 is active.

## v1 — Keras, 12 planes (legacy)

`v1/N1_6x64`, `v1/N1_10x64`, `v1/N1_12x128`, `v1/N1_15x256`: the first networks, trained in
Keras and exported to fp32, fp16 and int8. The current engine expects 17 planes, so these
networks can no longer be loaded by `src/engine`. Kept for the record; the fp32 export of
`N1_6x64` is an incomplete LFS pointer (132 bytes) — use fp16 or int8 to replay a benchmark.

## v2 — PyTorch, 17 planes (legacy)

`v2/nano_fp32.onnx`, `v2/nano_full_fp32.onnx`, `v2/small_fp32.onnx` and `v2/run_full/`
(checkpoints and histories). The nano v2 generation, superseded by v3. Kept for comparison;
do not reuse for a new run.

## v3 — PyTorch, 17 planes (active)

| File | Role | Size |
| :--- | :--- | ---: |
| `nano_ib48.onnx` | nano v3, speed reference | 0.5 MB |
| `nano_ib48_40m.onnx` | nano v3, 40 M positions | 0.5 MB |
| `nano_ib48_soup.onnx` + `.pt` | best/last weight soup (α = 0.5) | 0.5 MB |
| `small_res3_40m.onnx` | small v3 screening | 0.8 MB |
| `medium_m_res12_64.onnx` | medium tier, not adopted | 4.0 MB |
| `large_l_hyb_8res_2att_192_best.onnx` | large offline tier, best external top-1 (53.35%) | 26.1 MB |
| `run_clean/` | nano v3 checkpoints and history | — |

The **deployed** network is not in this folder: it is
`docs/mesures/run_small_res8_64/small_res8_64_best.onnx`
(md5 `43d3ddb9b3503afd4c9df63043d788f7`), copied to `default-net.onnx` in the bot stack.
