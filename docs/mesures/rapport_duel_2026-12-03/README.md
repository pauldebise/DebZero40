# Duel au temps égal — small_res8_64 contre nano_ib48

**Date** : 3 décembre 2026, 07 h 29 – 09 h 09 UTC
**Protocole** : 200 parties, 1 000 ms par coup pour les deux moteurs, 100 ouvertures jouées
deux fois avec couleurs inversées, 3 parties en parallèle, priorité basse.
**Conditions** : VPS 4 vCPU, même binaire, même temps, réseaux différents.

## Résultat

| | nano_ib48 (référence) | small_res8_64 (candidat) |
| :--- | ---: | ---: |
| Score | 34,0 % | **66,0 %** (IC95 : 60,0 – 72,0) |
| Victoires / nulles / défaites | 53 / 30 / 117 | **117 / 30 / 53** |
| Écart Elo | — | **+115** (IC95 : +70 à +164) |
| Nœuds par coup (médiane) | 301 | 168 |
| Latence par position | 0,43 ms | 1,26 ms |

Le candidat gagne **en cherchant 1,8 fois moins de nœuds** : à temps égal, la qualité de
l'évaluation compense largement son coût par position.

## Détail par couleur

- Candidat avec les Blancs : 75 V / 9 N / 16 D → **79,5 %**
- Candidat avec les Noirs : 42 V / 21 N / 37 D → **52,5 %**

L'écart entre couleurs (27 points) est net : le réseau exploite l'initiative quand il l'a,
mais ne domine pas avec les Noirs.

## Autres observations

- 170 parties sur 200 décisives (85 %), longueur moyenne 110 demi-coups (max 297).
- Une seule nulle courte — pas de problème de répétition ou de table.
- L'intervalle de confiance ne recoupe plus l'égalité à partir de la partie 23.

## Graphiques

- `1_score_cumule.png` — score cumulé et intervalle de confiance.
- `2_bilan.png` — victoires/nulles/défaites et score par couleur.
- `3_noeuds.png` — nœuds par coup à temps égal et distribution des profondeurs.

Données brutes : `docs/mesures/duel_small_vs_nano.json`.
