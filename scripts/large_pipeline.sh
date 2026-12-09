#!/usr/bin/env bash
# Palier « large » — préparation des données, criblage et run final, à exécuter SUR le pod.
#
#   bash scripts/large_pipeline.sh prep [liste]   # télécharge et convertit les tars en shards
#   bash scripts/large_pipeline.sh screen         # 3 candidats × graine 0, puis graine 1 sur les 2 premiers
#   bash scripts/large_pipeline.sh full [variante]# run final 40 M × EPOCHS, trois jeux séparés
#   bash scripts/large_pipeline.sh export [variante]
#   bash scripts/large_pipeline.sh eval [variante]  # top-1 externe sur le jeu gelé
#   bash scripts/large_pipeline.sh status         # où en sont les runs
#
# Variables : DATA (défaut /workspace/shards), RUNS (/workspace/runs), EXT (/workspace/shards/externe),
# LIST (les trois candidats), EPOCHS (10), SCREEN_EPOCHS (4), PY (python).
# Ajouter --dry-run n'importe où pour n'afficher que les commandes.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

PY=${PY:-python}
DATA=${DATA:-/workspace/shards}
RUNS=${RUNS:-/workspace/runs}
EXT=${EXT:-/workspace/shards/externe}
LIST=${LIST:-"l_res16_128 l_hyb_8res_2att_192 l_vit16_d384_l10"}
EPOCHS=${EPOCHS:-10}
SCREEN_EPOCHS=${SCREEN_EPOCHS:-4}
TARS=${TARS:-scripts/large_tars_screen.txt}
TARS_DIR=${TARS_DIR:-/workspace/tars}

PHASE=${1:-}
ARG=${2:-}
DRY=0
for a in "$@"; do [[ "$a" == "--dry-run" ]] && DRY=1; done

say() { printf '\n== %s ==\n' "$*"; }
die() { printf 'ERREUR : %s\n' "$*" >&2; exit 1; }
run() {
  printf '+ %s\n' "$*"
  if [[ $DRY -eq 0 ]]; then "$@"; fi
}

need_python() {
  [[ $DRY -eq 1 ]] && return 0
  "$PY" -c "import chess, numpy" 2>/dev/null || run "$PY" -m pip install -q chess numpy
}

TRAIN_COMMON=(
  --arch v3 --batch 4096 --lr 3e-3 --wdl-weight 1.0
  --warmup-epochs 0.5 --no-decay-bias-bn
  --amp --workers 8 --shard-local
)

# Renvoie les variantes classées par top-1 de validation (dernière époque), meilleure d'abord.
rank_runs() {
  "$PY" - "$@" <<'PY'
import json, os, sys
rows = []
for run in sys.argv[1:]:
    hist = os.path.join(run, "history.jsonl")
    if not os.path.exists(hist):
        continue
    last = None
    for line in open(hist, encoding="utf-8"):
        last = json.loads(line)
    if last:
        rows.append((last["val"]["top1"], last["val"]["wdl_acc"], os.path.basename(run)))
for top1, wdl, name in sorted(rows, reverse=True):
    print(f"{name}\t{top1:.4f}\t{wdl:.4f}")
PY
}

subset_screen() {
  local subset="$RUNS/shards_screen"
  [[ $DRY -eq 0 ]] || { echo "liens vers 100 shards d'entraînement + 2 de sélection dans $subset"; return 0; }
  [[ -d "$DATA/train" ]] || die "shards absents : $DATA/train (lancer prep)"
  mapfile -t train < <(ls "$DATA"/train/*.npz | sort)
  mapfile -t sel < <(ls "$DATA"/sel/*.npz | sort)
  [[ ${#train[@]} -ge 100 ]] || die "100 shards d'entraînement attendus, ${#train[@]} trouvés"
  [[ ${#sel[@]} -ge 2 ]] || die "2 shards de sélection attendus, ${#sel[@]} trouvés"
  mkdir -p "$subset"
  rm -f "$subset"/*.npz
  for f in "${train[@]:0:100}" "${sel[@]: -2}"; do ln -s "$f" "$subset/"; done
  echo "$(ls "$subset"/*.npz | wc -l) shards dans $subset (100 train, 2 sélection)"
}

case "$PHASE" in

  prep)
    if [[ -n "$ARG" && "$ARG" != --dry-run ]]; then TARS="$ARG"; fi
    say "préparation des shards depuis $TARS"
    need_python
    run "$PY" scripts/prep_large.py --tars-file "$TARS" --out "$DATA" \
      --tars-dir "$TARS_DIR" --downloads 4 --conversions 8
    ;;

  screen)
    say "criblage : $LIST, graine 0 sur les trois, puis graine 1 sur les deux premiers"
    need_python
    run mkdir -p "$RUNS"
    subset_screen
    for v in $LIST; do
      out="$RUNS/sc_${v}_s0"
      run "$PY" -u -m src.train.train --shards "$RUNS/shards_screen" --variant "$v" \
        "${TRAIN_COMMON[@]}" --val-shards 2 --epochs "$SCREEN_EPOCHS" --seed 0 \
        --select-metric policy --out "$out" --history "$out/history.jsonl"
    done
    say "classement après la graine 0"
    top2=(sc_l_res16_128_s0 sc_l_hyb_8res_2att_192_s0)
    if [[ $DRY -eq 0 ]]; then
      rank_runs "$RUNS"/sc_*_s0 | tee "$RUNS/screen_rank_s0.txt"
      mapfile -t top2 < <(cut -f1 "$RUNS/screen_rank_s0.txt" | head -2)
      [[ ${#top2[@]} -eq 2 ]] || die "classement illisible : $RUNS/screen_rank_s0.txt"
    fi
    say "graine 1 sur ${top2[*]}"
    for name in "${top2[@]}"; do
      v=${name#sc_}; v=${v%_s0}
      out="$RUNS/sc_${v}_s1"
      run "$PY" -u -m src.train.train --shards "$RUNS/shards_screen" --variant "$v" \
        "${TRAIN_COMMON[@]}" --val-shards 2 --epochs "$SCREEN_EPOCHS" --seed 1 \
        --select-metric policy --out "$out" --history "$out/history.jsonl"
    done
    say "classement final (moyenne des graines disponibles)"
    if [[ $DRY -eq 0 ]]; then
      rank_runs "$RUNS"/sc_* | tee "$RUNS/screen_rank.txt"
      touch "$RUNS/SCREEN_DONE"
    fi
    ;;

  full)
    v=${ARG:-}
    [[ -n "$v" ]] || die "variante attendue : full <variante>"
    out="$RUNS/$v"
    say "run complet : $v, $EPOCHS époques, sélection sur la perte de politique"
    need_python
    [[ $DRY -eq 1 || -d "$DATA/fit" ]] || die "shards absents : $DATA/fit (lancer prep avec la liste complète)"
    nsel=${NSEL:-0}
    if [[ $DRY -eq 0 ]]; then nsel=$(ls "$DATA"/sel/*.npz | wc -l); fi
    extra=()
    if [[ -f "$out/last.pt" ]]; then
      say "reprise depuis $out/last.pt"
      extra=(--resume "$out/last.pt")
    fi
    run "$PY" -u -m src.train.train --shards "$DATA/fit" --variant "$v" \
      "${TRAIN_COMMON[@]}" --val-shards "$nsel" --epochs "$EPOCHS" --select-metric policy \
      --patience 4 --min-delta 5e-5 --save-every-epoch \
      --out "$out" --history "$out/history.jsonl" "${extra[@]}"
    run touch "$out/DONE"
    ;;

  export)
    v=${ARG:-}
    [[ -n "$v" ]] || die "variante attendue : export <variante>"
    src="$RUNS/$v"
    [[ -f "$src/last.pt" ]] || die "checkpoint absent : $src/last.pt"
    for ck in best last; do
      [[ -f "$src/$ck.pt" ]] || continue
      run "$PY" -m src.train.export_onnx --checkpoint "$src/$ck.pt" \
        --out "nets/v3/large_${v}_${ck}.onnx"
    done
    ;;

  eval)
    v=${ARG:-}
    [[ -n "$v" ]] || die "variante attendue : eval <variante>"
    src="$RUNS/$v"
    for ck in best last; do
      [[ -f "$src/$ck.pt" ]] || continue
      run "$PY" bench/eval_net.py --checkpoint "$src/$ck.pt" --shards "$EXT"
    done
    ;;

  status)
    say "runs"
    for d in "$RUNS"/sc_* "$RUNS"/l_*; do
      [[ -d "$d" ]] || continue
      n=$(wc -l < "$d/history.jsonl" 2>/dev/null || echo 0)
      echo "$(basename "$d") : $n époque(s)$([[ -f $d/DONE ]] && echo ' — terminé')"
    done
    ;;

  *)
    sed -n '2,16p' "${BASH_SOURCE[0]}"
    exit 1
    ;;
esac
