# Plan — palier « medium » de la gamme v3

État au 6 décembre 2026. Suite du palier `small` (rapport du 3 décembre) et de la bascule
en production du 3-4 décembre. Aucun run payant lancé pour ce palier.

## 0. Où en est la gamme, mesuré

| palier | réseau | params | Mop | latence VPS | nps | top-1 externe | statut |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| nano | `nano_ib48` | 0,112 M | 6,35 | 0,43 ms | 1 017 | 43,75 % | référence de rollback |
| small | `small_res8_64` | 0,687 M | 38,69 | 1,19–1,26 ms | 553–576 | 48,94 % | **en production** |
| medium | `medium` (preset) | 0,340 M | 19,91 | 0,96 ms | 664 | — | jamais entraîné, **obsolète** |
| large | `large` (preset) | — | — | — | — | — | jamais mesuré |

Deux constats qui commandent la suite :

1. **Le preset `medium` du dépôt est un cul-de-sac.** Mesuré aujourd'hui : 0,34 M de
   paramètres, 19,91 Mop, 0,96 ms, 664 nps — plus lent que `small` en latence utile et
   deux fois plus petit en capacité. Il date de l'ancien schéma (blocs `ib`, contexte en
   fin de tronc, tête de valeur à 1 canal) dont le criblage du 2 décembre a montré le
   retard : −2,0 pt de top-1 et −6,0 pt de WDL à budget égal. Il doit être remplacé, pas
   entraîné.
2. **L'unité de calibrage de la gamme est fausse.** `BUDGETS` vise 5 / 12 / 25 / 70 Mop,
   mais le `small` retenu en fait 38,7 — parce qu'un bloc résiduel 3×3 exécute ~1,7× plus
   d'opérations par milliseconde qu'un bloc à goulot inversé. Les opérations ne prédisent
   pas les millisecondes. La gamme doit se calibrer en **millisecondes sur le cœur du VPS** :
   nano 0,43 / small 1,2 / medium ~1,8–2,1 / large ~3,5–5.

## 1. La variante mesurée (gratuit, fait aujourd'hui)

Six candidats construits avec la recette gagnante du 2 décembre (blocs `res` 3×3, contexte
global au milieu du tronc, tête de valeur 8 canaux / 128 cachés, tête bilinéaire), mesurés
avec `bench/bench_arch.py` — MAC comptés par crochets, latence = minimum de 60 passes
onnxruntime sur un cœur, 2 threads, overhead MCTS 0,55 ms.

| variante | params | Mop | latence | nps | déficit de nœuds vs prod |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `small_res8_64` (prod) | 0,687 M | 38,69 | 1,19 ms | 575 | ×1,00 |
| `m_res10_64` | 0,837 M | 48,12 | 1,48 ms | 492 | ×1,17 |
| `m_res12_64` | 0,987 M | 57,56 | **1,78 ms** | 429 | ×1,34 |
| `m_res9_72` | 0,943 M | 54,80 | 1,88 ms | 412 | ×1,40 |
| `m_res8_80` | 1,028 M | 60,14 | **1,90 ms** | 408 | ×1,41 |
| `m_res9_80` | 1,148 M | 67,56 | **2,11 ms** | 376 | ×1,53 |
| `m_res10_72` | 1,038 M | 60,77 | 2,24 ms | 358 | ×1,61 |
| `m_res10_80` | 1,265 M | 74,93 | 2,80 ms | 298 | ×1,93 |

**Ce que la mesure dit** : à latence égale, la profondeur bat la largeur sur ce CPU —
`m_res12_64` (57,6 Mop, 1,78 ms) devance `m_res8_80` (60,1 Mop, 1,90 ms) et `m_res10_72`
(60,8 Mop, 2,24 ms). `m_res10_72` est dominé (plus lent, moins d'opérations) : éliminé sans
run.

**Finalistes retenus pour le criblage payant** — un par hypothèse :

| rôle | variante | hypothèse testée |
| :--- | :--- | :--- |
| profondeur | `m_res12_64` | 12 blocs à 64 filtres : la capacité par la profondeur, au meilleur prix en ms |
| largeur | `m_res8_80` | 8 blocs à 80 filtres : la largeur paie-t-elle mieux à latence comparable ? |
| palier haut | `m_res9_80` | le vrai saut de latence (2,1 ms) justifie-t-il son coût en nœuds ? |
| témoin | `small_res8_64` | référence : le criblage doit reproduire ses 43,69 % du 2 décembre |

## 2. Les pré-runs, chiffrés

| # | pré-run | coût | ce qu'il élimine |
| :--- | :--- | ---: | :--- |
| P1 | Monter le volume `debzero-shards` (40 Go, EU-RO-1) sur un pod CPU et compter : 400 shards `clean`, ≥ 5 shards `externe`, intégrité d'un shard | 0,02 $ | le risque de lancer un run sans données ; si le volume est vide, il faut ~2 h de conversion avant tout entraînement |
| P2 | `bench/throughput.py --variant m_res12_64 --batches 50` sur le pod | 0,10 $ | l'extrapolation des débits : fixe les époques réelles au lieu de les supposer |
| P3 | Criblage 10 runs : 4 variantes + témoin, 2 graines, **4 époques × 10 M** | 1,80 $ | les variantes perdantes, avant le run long |
| P4 | Rien d'autre | 0 $ | MLH : déjà mesuré dans le bruit ; quantification : perdante sur ce CPU ; 40 M positions : mesuré sans gain et impossible sur 40 Go |

Le criblage suit la règle du 2 décembre : **il élimine, il ne classe pas** (bruit de graine
1,0 à 1,3 pt de top-1). Règle de décision écrite d'avance : retenir la variante au meilleur
top-1 de validation ; si deux sont à moins de 1 pt, prendre la moins lente.

Débits attendus sur le pod (extrapolés des 21 860 pos/s mesurés sur `small_res8_64` à
38,69 Mop, à confirmer en P2) : ~14 700 pos/s sur RTX 2000 Ada pour `m_res12_64`,
~20 800 sur A40 — soit **42 % moins cher par position sur l'Ada**, comme au run `small`.

## 3. Recette exacte du run complet

```
python -u -m src.train.train --arch v3 --variant m_res12_64 \
  --shards /workspace/shards/clean --val-shards 5 \
  --epochs 20 --batch 4096 --lr 3e-3 --wdl-weight 1.0 \
  --warmup-epochs 0.5 --no-decay-bias-bn --amp --workers 8 --shard-local \
  --select-metric policy --patience 4 --min-delta 5e-5 --save-every-epoch \
  --out /workspace/runs/medium --history /workspace/runs/medium/history.jsonl \
  && touch /workspace/runs/medium/DONE
```

- **20 M positions, 20 époques** (cosine jusqu'à zéro). 24 époques si le débit mesuré en P2
  laisse le run sous 2,3 $ ; la courbe `small` était encore ascendante à 24.
- **Correction obligatoire avant le run** : `scripts/small_pipeline.sh` passe
  `--wdl-weight 1.5` **sans** `--warmup-epochs 0.5` ni `--no-decay-bias-bn`. Ce n'est pas la
  recette retenue le 2 décembre (1,0 + warmup 0,5 + AdamW propre) : en l'état, le run final
  ne serait pas comparable au palier `small`. Le script doit être étendu (variantes en
  paramètre, recette à jour) et non réécrit.
- `--select-metric policy` : sans lui, `best.pt` est choisi sur la perte totale, dominée par
  la WDL qui oscille — mesuré sur `nano_ib48`, `best.pt` était moins bon que `last.pt`.
- `--save-every-epoch` : permet le model soup `best`/`last` si la WDL oscille.

## 4. Les tests qui décident

| test | outil | coût | seuil |
| :--- | :--- | ---: | :--- |
| top-1 externe `best` vs `last`, tar jamais utilisé | `bench/eval_net.py --max-positions 250000` | 0 $ (VPS) | le plus haut gagne ; c'est **la seule** mesure qui choisit |
| calibration WDL du modèle exporté | `bench/audit_wdl_calibration.py` | 0 $ | ECE ≤ celle de `small` (0,0835 Brier au soup) ; sinon documenter le biais par phase |
| latence de l'ONNX exporté | `bench/bench_arch.py` + `bench/check_onnx.py` | 0 $ | cohérente avec la mesure (1,78 ms ±10 %) |
| duel A/B à temps égal, 200 parties, 1 s/coup | `bench/match_time.py --parallel 3` | 0 $ (VPS, ~2 h) | **≥ 55 % et IC95 excluant 50 %** → adoption ; 50–55 % → référence de qualité, pas de bascule ; < 50 % → palier documenté comme cul-de-sac |

Le seuil de déploiement est chiffré d'avance : le candidat cherche ~1,3× moins de nœuds que
`small`. L'histoire du projet dit que ce déficit se compense (le `small` gagnait +115 Elo en
cherchant 1,72× moins de nœuds), mais c'est le duel qui tranche, pas le top-1. Vérifier dans
le bilan que les nœuds par coup diffèrent (sinon `NetPath` n'a pas été pris), et ventiler le
score par couleur.

## 5. Coût total, et l'écart avec le solde

| poste | coût |
| :--- | ---: |
| P1 vérification du volume (pod CPU) | 0,02 $ |
| P2 débit réel (pod GPU, 20 min) | 0,10 $ |
| P3 criblage, 10 runs sur RTX 2000 Ada | 1,80 $ |
| Run final 20 M × 20 époques (~7,6 h sur Ada) | 1,81 $ |
| Export ONNX + pod de récupération | 0,10 $ |
| Duel + évaluations externes | 0 $ (VPS) |
| **Total** | **3,83 $** |
| Fourchette avec aléas (stock, reprise, 24 époques) | 3,8 – 4,7 $ |

**Solde Runpod actuel : 0,68 $.** Il manque donc 3,2 à 4,0 $ : rien ne peut démarrer en
l'état. Recharger **10 $** laisse la marge pour un second run si le criblage est ambigu et
pour un duel de vérification sur pod — la leçon du 27 novembre (7,03 $ perdus sur un pod
resté allumé) et celle du 2 décembre (criblage rapatrié sans ses poids) disent qu'il faut
garder de quoi finir proprement.

## 6. Exécution

1. **Sauvegarde** : tag `baseline-paul` sur le commit courant + `git bundle` dans
   `~/backups/`, avant toute modification.
2. **Code** (délégué à `agy`, puis audité) : remplacer le preset `medium` par les trois
   finalistes mesurés, recaler `BUDGETS` en millisecondes, étendre le script de pipeline
   (liste de variantes et recette en paramètres). Tests verts avant de payer quoi que ce soit.
3. **Mission GPU pilotée par l'agent** : création du pod (GPU choisi par identifiant exact
   depuis `runpodctl gpu list`), marquage immédiat
   `runpod-watch.py --mark <pod> --mission medium --hours 12`, P1 → P2 → P3, rapatriement
   toutes les 15 min de `history.jsonl` et des `*.pt`, `DONE` en fin de commande.
4. **Rapatriement et suppression** : le chien de garde archive puis supprime ; vérifier un
   fichier daté côté VPS avant de faire confiance à la boucle.
5. **Duel et rapport** : duel dans une unité `systemd --user` (il survit à la session et ne
   subit pas le plafond mémoire du dashboard), puis `docs/RUN_MEDIUM.md`, les figures
   (`plot_history_v3.py`, `plot_arch_v3.py`, comparaison, calibration), une ligne dans
   `docs/EXPERIENCES.md` le jour même, commit (push sur accord explicite).

## 7. Livrables

- `docs/RUN_MEDIUM.md` : table des paramètres/opérations, recette, métriques époque par
  époque, lecture des courbes, calibration WDL, bilan.
- `docs/mesures/` : `courbes_medium.png`, `arch_medium.png`, `comparaison_medium_small.png`,
  `calibration_wdl_medium.png`, `history.jsonl`, log.
- Un ONNX exporté et vérifié, `best.pt`/`last.pt` archivés.
- La ligne de journal avec le coût réel.

## 8. Après ce palier

`large` (12 blocs × 112 filtres, expansion 4) n'est pas mesuré ; à l'échelle des mesures
ci-dessus il tombera autour de 4–6 ms, donc hors de la fenêtre utile du VPS : ce sera une
**référence de qualité** pour un GPU d'autrui, pas une cible de déploiement. À traiter quand
le palier `medium` aura une réponse, et avec un budget dédié.
