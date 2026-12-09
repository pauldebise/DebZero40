#!/usr/bin/env bash
# Gamme v3 — pipeline d'entraînement et de criblage, à exécuter SUR le pod Runpod.
#
#   bash scripts/small_pipeline.sh check            # pytest + les candidats de LIST se construisent
#   bash scripts/small_pipeline.sh data             # shards d'entraînement et jeu externe présents
#   bash scripts/small_pipeline.sh screen           # criblage variantes (LIST) × 2 graines, 4 époques
#   bash scripts/small_pipeline.sh full [variante]  # run complet, EPOCHS époques, arrêt sur courbe
#   bash scripts/small_pipeline.sh export [variante]
#   bash scripts/small_pipeline.sh eval [variante]  # top-1 externe best vs last
#
# Variables d'environnement :
#   DATA    shards d'entraînement      (défaut /workspace/shards/clean, 400 shards)
#   EXT     jeu externe gelé           (défaut /workspace/shards/externe, ≥ 5 shards)
#   RUNS    répertoire des runs        (défaut /workspace/runs)
#   PY      interpréteur               (défaut python : sur l'image pytorch, python3 n'a pas chess)
#   V       variante du run complet    (défaut small)
#   LIST    variantes du criblage      (défaut "small_res8_64 m_res12_64 m_res8_80 m_res9_80")
#   EPOCHS  époques du run complet     (défaut 20)
#
# Ajouter --dry-run n'importe où dans la ligne pour n'afficher que les commandes.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

PY=${PY:-python}
DATA=${DATA:-/workspace/shards/clean}
EXT=${EXT:-/workspace/shards/externe}
RUNS=${RUNS:-/workspace/runs}
V=${V:-small}
LIST=${LIST:-"small_res8_64 m_res12_64 m_res8_80 m_res9_80"}
EPOCHS=${EPOCHS:-20}

PHASE=${1:-}
ARG=${2:-}
DRY=0
for a in "$@"; do [[ "$a" == "--dry-run" ]] && DRY=1; done
[[ "$ARG" == "--dry-run" ]] && ARG=""

say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERREUR : %s\n' "$*" >&2; exit 1; }

run() {
  printf '+ %s\n' "$*"
  if [[ $DRY -eq 0 ]]; then "$@"; fi
}

need_python() {
  [[ $DRY -eq 1 ]] && return 0
  "$PY" -c "import chess, numpy" 2>/dev/null || {
    say "installation de chess/numpy/onnxruntime/onnx"
    run "$PY" -m pip install -q chess numpy onnxruntime onnx
  }
}

TRAIN_COMMON=(
  --arch v3 --batch 4096 --lr 3e-3 --wdl-weight 1.0
  --warmup-epochs 0.5 --no-decay-bias-bn
  --amp --workers 8 --shard-local --val-shards 5
)

case "$PHASE" in

  check)
    say "suite de tests (mécanique d'entraînement, encodage, export)"
    need_python
    run "$PY" -m pytest tests/ -q
    say "les candidats ($LIST) se construisent et s'exportent"
    for v in $LIST; do
      run "$PY" bench/bench_arch.py --models "v3:$v"
    done
    ;;

  data)
    say "shards d'entraînement : $DATA"
    n=$(ls "$DATA"/*.npz 2>/dev/null | wc -l)
    echo "$n shards"
    [[ "$n" -eq 400 ]] || die "400 shards attendus dans $DATA, trouvé $n"
    du -sh "$DATA"
    mapfile -t all < <(ls "$DATA"/*.npz | sort)
    echo "validation (5 derniers, ordre lexicographique) :"
    printf '  %s\n' "${all[@]: -5}"
    say "jeu externe : $EXT"
    m=$(ls "$EXT"/*.npz 2>/dev/null | wc -l)
    echo "$m shards"
    [[ "$m" -ge 5 ]] || die "jeu externe absent ou incomplet ($m shards) : le préparer avant d'évaluer"
    ;;

  screen)
    say "criblage : $LIST, 2 graines, 4 époques"
    need_python
    subset="$RUNS/shards_screen"
    if [[ $DRY -eq 0 ]]; then
      [[ -d "$DATA" ]] || die "shards absents : $DATA"
      mapfile -t all < <(ls "$DATA"/*.npz | sort)
      [[ ${#all[@]} -ge 205 ]] || die "au moins 205 shards nécessaires dans $DATA"
      mkdir -p "$subset"
      rm -f "$subset"/*.npz
      for f in "${all[@]:0:200}" "${all[@]: -5}"; do ln -s "$f" "$subset/"; done
      echo "$(ls "$subset"/*.npz | wc -l) shards dans $subset (200 train + 5 val)"
    fi
    for v in $LIST; do
      for s in 0 1; do
        out="$RUNS/sc_${v}_s${s}"
        run "$PY" -u -m src.train.train --shards "$subset" --variant "$v" \
          "${TRAIN_COMMON[@]}" --epochs 4 --seed "$s" --select-metric policy \
          --out "$out" --history "$out/history.jsonl"
      done
    done
    say "tableau comparatif (top-1 de validation, politique, WDL)"
    run "$PY" bench/compare_screen.py "$RUNS"/sc_*
    ;;

  full)
    v=${ARG:-$V}
    out="$RUNS/$v"
    say "run complet : $v, $EPOCHS époques, sélection sur la perte de politique"
    need_python
    if [[ $DRY -eq 0 ]]; then
      [[ -d "$DATA" ]] || die "shards absents : $DATA"
    fi
    run "$PY" -u -m src.train.train --shards "$DATA" --variant "$v" \
      "${TRAIN_COMMON[@]}" --epochs "$EPOCHS" --select-metric policy \
      --patience 4 --min-delta 5e-5 --save-every-epoch \
      --out "$out" --history "$out/history.jsonl"
    run touch "$out/DONE"
    ;;

  export)
    v=${ARG:-$V}
    src="$RUNS/$v"
    [[ -f "$src/last.pt" ]] || die "checkpoint absent : $src/last.pt"
    for ck in best last; do
      [[ -f "$src/$ck.pt" ]] || continue
      run "$PY" -m src.train.export_onnx --checkpoint "$src/$ck.pt" \
        --out "nets/v3/small_${v}_${ck}.onnx"
    done
    ;;

  eval)
    v=${ARG:-$V}
    src="$RUNS/$v"
    [[ -d "$EXT" ]] || die "jeu externe absent : $EXT"
    for ck in best last; do
      [[ -f "$src/$ck.pt" ]] || continue
      say "top-1 externe — $ck"
      run "$PY" bench/eval_net.py --checkpoint "$src/$ck.pt" --shards "$EXT" \
        --max-positions 250000
    done
    ;;

  *)
    sed -n '2,20p' "${BASH_SOURCE[0]}"
    exit 1
    ;;
esac
