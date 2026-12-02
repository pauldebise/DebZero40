#!/usr/bin/env bash
# Relance robuste du run 40M duo : le 1er passage est mort sur
#   curl: (92) HTTP/2 stream 0 was not closed cleanly
# pendant le lot t07..t12 (t07 tronqué), et `set -e` a tué le script parent.
# Ici : reprise des téléchargements (-C -), --http1.1, 8 essais, vérification
# de taille, un tar en échec ne tue plus le lot, 2e passe séquentielle.
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/DebZero40
cd /workspace/DebZero40

mkdir -p /tmp/tars /workspace/shards/train40m /workspace/shards/ext_20240405 /workspace/runs/debzero_40m
ts() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }

echo "=== $(ts) | RESTART data stage (hardening curl) ==="
rm -f /tmp/tars/*.tar

BASE="https://storage.lczero.org/files/training_data/test80"

convert_one() {
  local idx="$1" hr="$2"
  local fname="training-run1-test80-20240402-${hr}17.tar"
  local url="${BASE}/${fname}"
  local tpath="/tmp/tars/${fname}"
  local outdir="/workspace/shards/t${idx}"
  local n remote lsize
  n=$(ls /workspace/shards/train40m/s${idx}_*.npz 2>/dev/null | wc -l)
  if [ "$n" -ge 35 ]; then echo "[t${idx}] déjà converti ($n shards), skip"; return 0; fi
  mkdir -p "$outdir"
  remote=$(curl -fsSI --http1.1 --retry 5 --retry-all-errors "$url" | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
  if [ -z "$remote" ]; then echo "[t${idx}] HEAD KO ($(ts))"; return 1; fi
  lsize=$(stat -c%s "$tpath" 2>/dev/null || echo 0)
  if [ "$lsize" -ne "$remote" ]; then
    echo "[t${idx}] download ${fname} (${lsize}/${remote} déjà là) ($(ts))"
    if ! curl -fsSL --http1.1 --retry 8 --retry-delay 5 --retry-all-errors -C - "$url" -o "$tpath"; then
      echo "[t${idx}] DOWNLOAD FAILED ($(ts))"; return 1
    fi
  fi
  lsize=$(stat -c%s "$tpath" 2>/dev/null || echo 0)
  if [ "$lsize" -ne "$remote" ]; then echo "[t${idx}] INCOMPLET $lsize/$remote"; return 1; fi
  echo "[t${idx}] conversion ($(ts))"
  if ! python tools/lc0_to_shards.py --tar "$tpath" --out "$outdir" \
        --shard-size 50000 --max-positions 2000000 --min-visits 100; then
    echo "[t${idx}] CONVERSION FAILED ($(ts))"; return 1
  fi
  rm -f "$tpath"
  for f in "$outdir"/shard_*.npz; do
    [ -e "$f" ] || continue
    mv "$f" "/workspace/shards/train40m/s${idx}_$(basename "$f")"
  done
  rmdir "$outdir" 2>/dev/null || true
  echo "[t${idx}] OK ($(ls /workspace/shards/train40m/s${idx}_*.npz | wc -l) shards) ($(ts))"
}

HOURS=(00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19)
FAILED=()
BATCH=4
for ((i=0; i<${#HOURS[@]}; i+=BATCH)); do
  pids=(); idxs=()
  for ((j=i; j<i+BATCH && j<${#HOURS[@]}; j++)); do
    idx=$(printf "%02d" $((j+1)))
    convert_one "$idx" "${HOURS[$j]}" &
    pids+=($!); idxs+=("$idx")
  done
  for k in "${!pids[@]}"; do
    if ! wait "${pids[$k]}"; then FAILED+=("${idxs[$k]}"); fi
  done
  echo "=== Lot $((i/BATCH+1)) fini | shards: $(ls /workspace/shards/train40m/*.npz | wc -l) | libres: $(df -h /workspace | tail -1 | awk '{print $4}') | échecs: ${FAILED[*]:-aucun} ($(ts)) ==="
done

# 2e passe séquentielle sur les échecs
for idx in "${FAILED[@]:-}"; do
  [ -z "$idx" ] && continue
  hr="${HOURS[$((10#$idx-1))]}"
  echo "[t${idx}] 2e passe séquentielle"
  convert_one "$idx" "$hr" || echo "[t${idx}] ÉCHEC DÉFINITIF"
done

n=$(ls /workspace/shards/train40m/*.npz | wc -l)
echo "=== $(ts) | DATA: $n shards ($((n*50000/1000000)) M positions) ==="
if [ "$n" -lt 720 ]; then echo "!!! ABANDON: seulement $n shards (< 36 M positions)"; exit 1; fi
touch /workspace/runs/STAGE_DATA_DONE

train_and_eval() {
  local variant="$1"
  local outdir="/workspace/runs/${variant}_40m"
  echo "=== $(ts) | TRAINING ${variant} (16 époques x 40M) ==="
  python -m src.train.train \
    --shards /workspace/shards/train40m \
    --arch v3 --variant "$variant" \
    --epochs 16 --batch 4096 --lr 3e-3 --amp --workers 8 --shard-local \
    --wdl-weight 1.5 --mlh-weight 0.02 --mlh-scale 100 \
    --val-shards 5 --select-metric combined --combined-wdl-weight 0.25 \
    --save-every-epoch --patience 5 --min-delta 5e-5 \
    --out "$outdir" || { echo "!!! TRAIN ${variant} FAILED"; return 1; }

  echo "=== $(ts) | EXPORT ONNX ${variant} ==="
  python -m src.train.export_onnx --checkpoint "${outdir}/best.pt" \
    --out "${outdir}/${variant}_40m.onnx" --opset 17 || { echo "!!! EXPORT ${variant} FAILED"; return 1; }

  echo "=== $(ts) | EXTERNAL EVAL ${variant} (100k pos, 20240405) ==="
  python bench/eval_net.py --checkpoint "${outdir}/best.pt" \
    --shards /workspace/shards/ext_20240405 --max-positions 100000 | tee "${outdir}/ext_eval.txt"
}

train_and_eval small_res3 || exit 1
touch /workspace/runs/STAGE_SMALL_DONE
train_and_eval nano_ib48 || exit 1
touch /workspace/runs/STAGE_NANO_DONE
echo "=== $(ts) | ALL DONE ==="
touch /workspace/runs/debzero_40m/DONE
