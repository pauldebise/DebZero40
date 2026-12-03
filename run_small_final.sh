#!/usr/bin/env bash
# Run final de la gamme small : small_res8_64 sur 20 M positions, 24 époques.
# Recette retenue le 02/12 : lr 3e-3, wdl_weight 1.0, warmup 0.5 époque,
# AdamW sans weight decay sur biais/BatchNorm, sélection combinée.
# Exporte l'ONNX de best et last, évalue les deux, puis écrit DONE.
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/DebZero40
cd /workspace/DebZero40

OUT=/workspace/runs/small_res8_64_20m
SHARDS=/workspace/shards/clean
mkdir -p "$OUT"
ts() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }

echo "=== $(ts) | START run final small_res8_64 (20 M, 24 époques) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

python -m src.train.train \
  --shards "$SHARDS" --val-shards 5 \
  --arch v3 --variant small_res8_64 \
  --epochs 24 --batch 4096 \
  --lr 3e-3 --wdl-weight 1.0 --weight-decay 0.01 \
  --warmup-epochs 0.5 --no-decay-bias-bn \
  --amp --shard-local --workers 5 \
  --select-metric combined --combined-wdl-weight 0.5 \
  --patience 0 --seed 42 \
  --out "$OUT"
rc=$?
if [ "$rc" -ne 0 ]; then echo "=== $(ts) | TRAIN FAILED rc=$rc ==="; exit "$rc"; fi

echo "=== $(ts) | Export ONNX ==="
for ck in best last; do
  if [ -f "$OUT/${ck}.pt" ]; then
    python -m src.train.export_onnx --checkpoint "$OUT/${ck}.pt" \
      --out "$OUT/small_res8_64_${ck}.onnx" --opset 17 || echo "export $ck KO"
  fi
done
ls -la "$OUT"

echo "=== $(ts) | Évaluation des deux checkpoints sur la validation ==="
for ck in best last; do
  if [ -f "$OUT/${ck}.pt" ]; then
    echo "--- $ck ---"
    python -m bench.eval_net --checkpoint "$OUT/${ck}.pt" \
      --shards "$SHARDS" --max-positions 100000 || echo "eval $ck KO"
  fi
done

echo "=== $(ts) | ALL DONE ==="
touch "$OUT/DONE"
