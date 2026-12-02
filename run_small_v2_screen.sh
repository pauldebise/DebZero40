#!/usr/bin/env bash
# Tuning d'hyperparamètres + criblage complet de la gamme small v2 (incluant res 8x64).
# 1. Préparation de 10 M positions (5 tars test80, --min-visits 100) + sous-ensemble 5 M
# 2. Phase 1 : 6 runs de tuning sur small_res5_64 (5 M, 4 époques, graine 42)
# 3. Phase 2 : 6 architectures (nano_ib48 témoin + 5 small_*) sur 10 M, 4 époques, graine 42
# 4. Phase 3 : 2e graine (101) sur les 2 meilleurs candidats small_*
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/DebZero40
cd /workspace/DebZero40

RUN_ROOT=/workspace/runs/small_v2
SHARDS10=/workspace/shards/train10m
SHARDS5=/workspace/shards/train5m
mkdir -p /tmp/tars "$SHARDS10" "$SHARDS5" "$RUN_ROOT"

ts() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }

echo "=== $(ts) | 0. Environment check ==="
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'torch:', torch.__version__)"
pip install -q python-chess onnx onnxruntime

echo "=== $(ts) | 1. Download & convert 5 tars (10M positions) ==="
BASE="https://storage.lczero.org/files/training_data/test80"

convert_one() {
  local idx="$1" hr="$2"
  local fname="training-run1-test80-20240402-${hr}17.tar"
  local url="${BASE}/${fname}"
  local tpath="/tmp/tars/${fname}"
  local outdir="/workspace/shards/t${idx}"
  local n remote lsize
  n=$(ls "${SHARDS10}/s${idx}_"*.npz 2>/dev/null | wc -l)
  if [ "$n" -ge 35 ]; then
    echo "[t${idx}] déjà converti ($n shards), skip"
    return 0
  fi
  mkdir -p "$outdir"
  remote=$(curl -fsSI --http1.1 --retry 5 --retry-all-errors "$url" | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
  if [ -z "$remote" ]; then echo "[t${idx}] HEAD KO"; return 1; fi
  lsize=$(stat -c%s "$tpath" 2>/dev/null || echo 0)
  if [ "$lsize" -ne "$remote" ]; then
    echo "[t${idx}] download ${fname} ($(ts))"
    if ! curl -fsSL --http1.1 --retry 8 --retry-delay 5 --retry-all-errors -C - "$url" -o "$tpath"; then
      echo "[t${idx}] DOWNLOAD FAILED"; return 1
    fi
  fi
  lsize=$(stat -c%s "$tpath" 2>/dev/null || echo 0)
  if [ "$lsize" -ne "$remote" ]; then echo "[t${idx}] INCOMPLET $lsize/$remote"; return 1; fi
  echo "[t${idx}] conversion ($(ts))"
  if ! python tools/lc0_to_shards.py --tar "$tpath" --out "$outdir" \
        --shard-size 50000 --max-positions 2000000 --min-visits 100; then
    echo "[t${idx}] CONVERSION FAILED"; return 1
  fi
  for f in "$outdir"/shard_*.npz; do
    [ -f "$f" ] || continue
    mv "$f" "${SHARDS10}/s${idx}_$(basename "$f")"
  done
  rm -f "$tpath"
  rm -rf "$outdir"
  echo "[t${idx}] OK ($(ls "${SHARDS10}/s${idx}_"*.npz 2>/dev/null | wc -l) shards) ($(ts))"
}

# 5 téléchargements + conversions en parallèle, puis rattrapage séquentiel si besoin
for pair in "01:00" "02:01" "03:02" "04:03" "05:04"; do
  idx="${pair%%:*}"; hr="${pair##*:}"
  convert_one "$idx" "$hr" &
done
wait
for pair in "01:00" "02:01" "03:02" "04:03" "05:04"; do
  idx="${pair%%:*}"; hr="${pair##*:}"
  convert_one "$idx" "$hr" || exit 1
done

TOTAL_SHARDS=$(ls "${SHARDS10}"/*.npz 2>/dev/null | wc -l)
echo "=== $(ts) | Total shards 10M: ${TOTAL_SHARDS} ==="
if [ "$TOTAL_SHARDS" -lt 150 ]; then
  echo "ERREUR: pas assez de shards (${TOTAL_SHARDS})"
  exit 1
fi

# Sous-ensemble 5 M : 100 premiers shards + 5 derniers shards (= même validation que 10 M)
rm -f "${SHARDS5}"/*.npz
ALL_LIST=("${SHARDS10}"/*.npz)
N_ALL=${#ALL_LIST[@]}
for ((i=0; i<100 && i<N_ALL-5; i++)); do
  ln -s "${ALL_LIST[$i]}" "${SHARDS5}/$(basename "${ALL_LIST[$i]}")"
done
for ((i=N_ALL-5; i<N_ALL; i++)); do
  ln -s "${ALL_LIST[$i]}" "${SHARDS5}/$(basename "${ALL_LIST[$i]}")"
done
echo "=== $(ts) | Sous-ensemble 5M prêt: $(ls "${SHARDS5}"/*.npz | wc -l) shards ==="

run_train() {
  local tag="$1" shards="$2" variant="$3" seed="$4" lr="$5" wdl="$6" extra="$7"
  local out="${RUN_ROOT}/${tag}"
  if [ -f "${out}/DONE_RUN" ]; then
    echo "=== $(ts) | [${tag}] déjà fait, skip ==="
    return 0
  fi
  echo "=== $(ts) | START ${tag} (variant=${variant} seed=${seed} lr=${lr} wdl=${wdl} extra='${extra}') ==="
  mkdir -p "$out"
  # shellcheck disable=SC2086
  python -m src.train.train \
    --shards "$shards" --val-shards 5 \
    --arch v3 --variant "$variant" \
    --epochs 4 --batch 4096 \
    --lr "$lr" --wdl-weight "$wdl" --weight-decay 0.01 \
    --amp --shard-local --workers 4 \
    --select-metric combined --combined-wdl-weight 0.5 \
    --patience 0 --seed "$seed" \
    --out "$out" $extra
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "=== $(ts) | FAILED ${tag} (rc=$rc) ==="
    return "$rc"
  fi
  touch "${out}/DONE_RUN"
  echo "=== $(ts) | DONE ${tag} ==="
}

echo "=== $(ts) | 2. PHASE 1 : Tuning hyperparamètres (5M, 4 époques, graine 42) ==="
run_train "T1_base_v1"   "$SHARDS5" "small_res5_64_v1" 42 3e-3   1.5 ""
run_train "T2_arch_v2"   "$SHARDS5" "small_res5_64"    42 3e-3   1.5 ""
run_train "T3_warm_lr3"  "$SHARDS5" "small_res5_64"    42 3e-3   1.5 "--warmup-epochs 0.5 --no-decay-bias-bn"
run_train "T4_lr2"       "$SHARDS5" "small_res5_64"    42 2e-3   1.5 "--warmup-epochs 0.5 --no-decay-bias-bn"
run_train "T5_lr45"      "$SHARDS5" "small_res5_64"    42 4.5e-3 1.5 "--warmup-epochs 0.5 --no-decay-bias-bn"
run_train "T6_wdl1"      "$SHARDS5" "small_res5_64"    42 3e-3   1.0 "--warmup-epochs 0.5 --no-decay-bias-bn"

echo "=== $(ts) | Sélection automatique des meilleurs hyperparamètres ==="
python - <<'PY'
import json, os

root = "/workspace/runs/small_v2"
configs = {
    "T1_base_v1":  {"lr": "3e-3",   "wdl": "1.5", "extra": ""},
    "T2_arch_v2":  {"lr": "3e-3",   "wdl": "1.5", "extra": ""},
    "T3_warm_lr3": {"lr": "3e-3",   "wdl": "1.5", "extra": "--warmup-epochs 0.5 --no-decay-bias-bn"},
    "T4_lr2":      {"lr": "2e-3",   "wdl": "1.5", "extra": "--warmup-epochs 0.5 --no-decay-bias-bn"},
    "T5_lr45":     {"lr": "4.5e-3", "wdl": "1.5", "extra": "--warmup-epochs 0.5 --no-decay-bias-bn"},
    "T6_wdl1":     {"lr": "3e-3",   "wdl": "1.0", "extra": "--warmup-epochs 0.5 --no-decay-bias-bn"},
}

results = []
for tag, cfg in configs.items():
    hp = os.path.join(root, tag, "history.jsonl")
    if not os.path.exists(hp):
        continue
    rows = [json.loads(l) for l in open(hp) if l.strip()]
    best = max(rows, key=lambda r: r["val"]["top1"] + 0.5 * r["val"]["wdl_acc"])
    v = best["val"]
    comb = v["top1"] + 0.5 * v["wdl_acc"]
    results.append({
        "tag": tag, "epoch": best["epoch"], "top1": v["top1"], "wdl_acc": v["wdl_acc"],
        "policy_loss": v["policy_loss"], "wdl_loss": v["wdl_loss"], "combined": comb,
        **cfg,
    })

results.sort(key=lambda r: (r["combined"], -r["policy_loss"]), reverse=True)
print("=== Résultats Phase 1 (Tuning) ===")
for r in results:
    print(f"  {r['tag']:<14} ep={r['epoch']} top1={r['top1']*100:5.2f}% wdl={r['wdl_acc']*100:5.2f}% pol={r['policy_loss']:.4f} comb={r['combined']:.4f}")

# On choisit parmi T2..T6 (les recettes sur small_res5_64)
pool = [r for r in results if r["tag"] != "T1_base_v1"] or results
winner = pool[0]
with open(os.path.join(root, "best_hparams.json"), "w") as f:
    json.dump({"winner": winner, "all": results}, f, indent=2)
print("Recette retenue:", winner["tag"], "lr=", winner["lr"], "wdl=", winner["wdl"], "extra=", winner["extra"])
PY

BEST_LR=$(python -c "import json; print(json.load(open('${RUN_ROOT}/best_hparams.json'))['winner']['lr'])")
BEST_WDL=$(python -c "import json; print(json.load(open('${RUN_ROOT}/best_hparams.json'))['winner']['wdl'])")
BEST_EXTRA=$(python -c "import json; print(json.load(open('${RUN_ROOT}/best_hparams.json'))['winner']['extra'])")

echo "=== $(ts) | 3. PHASE 2 : Criblage des 6 architectures (10M, 4 époques, graine 42) ==="
echo "Hyperparamètres retenus : lr=${BEST_LR} wdl=${BEST_WDL} extra='${BEST_EXTRA}'"

for var in nano_ib48 small_ib6_64 small_res5_64 small_res6_56 small_res6_64 small_res8_64; do
  run_train "S_${var}_s42" "$SHARDS10" "$var" 42 "$BEST_LR" "$BEST_WDL" "$BEST_EXTRA"
done

echo "=== $(ts) | Sélection des 2 finalistes small_* pour la 2e graine ==="
TOP2=$(python - <<'PY'
import json, os
root = "/workspace/runs/small_v2"
variants = ["small_ib6_64", "small_res5_64", "small_res6_56", "small_res6_64", "small_res8_64"]
scored = []
for v in variants:
    hp = os.path.join(root, f"S_{v}_s42", "history.jsonl")
    if not os.path.exists(hp):
        continue
    rows = [json.loads(l) for l in open(hp) if l.strip()]
    best = max(rows, key=lambda r: r["val"]["top1"] + 0.5 * r["val"]["wdl_acc"])
    comb = best["val"]["top1"] + 0.5 * best["val"]["wdl_acc"]
    scored.append((comb, -best["val"]["policy_loss"], v))
scored.sort(reverse=True)
print(" ".join(x[2] for x in scored[:2]))
PY
)
echo "=== $(ts) | 4. PHASE 3 : 2e graine (101) sur les 2 finalistes : ${TOP2} ==="
for var in $TOP2; do
  run_train "S_${var}_s101" "$SHARDS10" "$var" 101 "$BEST_LR" "$BEST_WDL" "$BEST_EXTRA"
done

echo "=== $(ts) | 5. Synthèse complète ==="
python - <<'PY'
import json, os, glob

root = "/workspace/runs/small_v2"
summary = {"tuning": [], "screen": []}
for hp in sorted(glob.glob(os.path.join(root, "*", "history.jsonl"))):
    tag = os.path.basename(os.path.dirname(hp))
    rows = [json.loads(l) for l in open(hp) if l.strip()]
    if not rows:
        continue
    best = max(rows, key=lambda r: r["val"]["top1"] + 0.5 * r["val"]["wdl_acc"])
    last = rows[-1]
    rec = {
        "tag": tag,
        "best_epoch": best["epoch"],
        "best_top1": round(best["val"]["top1"] * 100, 3),
        "best_wdl": round(best["val"]["wdl_acc"] * 100, 3),
        "best_pol": round(best["val"]["policy_loss"], 4),
        "best_wdl_loss": round(best["val"]["wdl_loss"], 4),
        "best_comb": round(best["val"]["top1"] + 0.5 * best["val"]["wdl_acc"], 5),
        "last_top1": round(last["val"]["top1"] * 100, 3),
        "last_wdl": round(last["val"]["wdl_acc"] * 100, 3),
    }
    if tag.startswith("T"):
        summary["tuning"].append(rec)
    else:
        summary["screen"].append(rec)

with open(os.path.join(root, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

lines = ["=== PHASE 1 : TUNING (5M, 4 ep) ==="]
for r in sorted(summary["tuning"], key=lambda x: x["best_comb"], reverse=True):
    lines.append(f"  {r['tag']:<16} ep={r['best_epoch']} top1={r['best_top1']:5.2f}% wdl={r['best_wdl']:5.2f}% pol={r['best_pol']:.4f} wdl_l={r['best_wdl_loss']:.4f}")
lines.append("")
lines.append("=== PHASE 2 & 3 : CRIBLAGE (10M, 4 ep) ===")
for r in sorted(summary["screen"], key=lambda x: x["best_comb"], reverse=True):
    lines.append(f"  {r['tag']:<22} ep={r['best_epoch']} top1={r['best_top1']:5.2f}% wdl={r['best_wdl']:5.2f}% pol={r['best_pol']:.4f} wdl_l={r['best_wdl_loss']:.4f}")

txt = "\n".join(lines) + "\n"
with open(os.path.join(root, "summary.txt"), "w") as f:
    f.write(txt)
print(txt)
PY

touch "${RUN_ROOT}/DONE"
echo "=== $(ts) | ALL DONE ==="
