# Suivi 24 h de `small_res8_64` en production

**Période** : 3 décembre 2026 10:47 UTC → 4 décembre 2026 10:51 UTC (24,1 h)
**Réseau déployé** : `nets/v3/small_res8_64.onnx`, md5 `43d3ddb9b3503afd4c9df63043d788f7`
**Référence** : `nano_ib48`, fenêtre 1er décembre 15:14 → 3 décembre 10:47 UTC (82 parties)
**Données brutes** : `suivi_small_24h_2026-12-03.json` · figure : `suivi_small_24h_2026-12-03.png`

## Résultat

| | `nano_ib48` (réf.) | `small_res8_64` (24 h) |
| :--- | ---: | ---: |
| Parties terminées | 82 | 119 |
| V / D / N | 55 / 14 / 13 | 97 / 16 / 6 |
| Score | 75,0 % | **84,0 %** (IC95 77,4 – 90,6) |
| Blancs | 77,0 % (n=50) | **87,3 %** (n=59) |
| Noirs | 71,9 % (n=32) | **80,8 %** (n=60) |
| Défaites à la pendule | 0 | **0** |
| Erreurs moteur | 6 | **0** |
| Redémarrages | 2 | 1 |

L'écart de 9 points entre les deux fenêtres n'est **pas significatif à lui seul**
(z = 1,55 ; p ≈ 0,12) : c'est le duel au temps égal (66,0 %, +115 Elo [+70 ; +164]) qui
établit la force. La production confirme, elle ne prouve pas.

## Par cadence

| Cadence | Parties | Score | Pendule |
| :--- | ---: | ---: | ---: |
| bullet | 57 | 87,7 % | 0 |
| blitz | 53 | 81,1 % | 0 |
| rapid | 9 | 77,8 % | 0 |
| classical | 0 | — | — |

## Elo Lichess

| Cadence | t = 0 | 24 h | Δ |
| :--- | ---: | ---: | ---: |
| bullet | 1923 | 2044 | **+121** |
| blitz | 1896 | 2018 | **+122** |
| rapid | 2065 | 2089 | +24 |
| classical | 1942 | 1942 | 0 (aucune partie) |

## Comportement moteur

| Métrique (médiane) | `nano_ib48` | `small_res8_64` |
| :--- | ---: | ---: |
| nps | 853 | 544 (×0,64) |
| nœuds par coup | 3 764 | 1 498 (×0,40) |
| `seldepth` | 9,0 | 8,0 |
| Durée murale par coup | 3 896 ms | 2 432 ms |
| Coups ponderhit | 2 497 / 5 352 (46,7 %) | 3 828 / 7 654 (50,0 %) |
| Ponderhits > 25 % de l'horloge | 9 | 2 |

Le réseau est **36 % plus lent par position** mais rend ses coups en **38 % moins de temps** :
il compense sa lenteur par un arbre plus étroit (2,5× moins de nœuds) et une meilleure
évaluation. Aucun drapeau, aucune erreur moteur, deux ponderhits au-dessus du quart de
l'horloge contre neuf pour `nano`.

## Anomalies

- **1 redémarrage** le 3 décembre à 16:14:32 UTC : conteneur recréé proprement
  (`StartedAt` 16:14:30, `RestartCount` 0, `OOMKilled` false, code de sortie 0), aucune
  partie en cours (la précédente s'était achevée à 15:56). Aucune trace dans les journaux
  de l'agent : recréation externe (manuelle), sans impact mesurable.
- 2 parties abandonnées (`aborted`) et 1 en cours à l'heure du bilan, exclues du score.

## Verdict

`small_res8_64` est **validé en production** : +9 points de score sur 24 h, +121/+122 Elo
en bullet et blitz, zéro défaite à la pendule, zéro erreur moteur. L'asymétrie Blancs/Noirs
reste présente (6,5 points) mais très inférieure aux 27 points du duel : le réseau tient
avec les Noirs en conditions réelles.
