# Rapport — palier `small`, 2 et 3 décembre 2026

## Résultat en une ligne

`small_res8_64` entraîné 20 M positions × 24 époques atteint **48,94 % de top-1 et
87,77 % de WDL sur 100 000 positions jamais vues**, contre 43,75 % / 85,7 % pour
`nano_ib48` en production. Il coûte **1,26 ms par position** (553 nps) contre 0,43 ms
(1 017 nps) : la force réelle devra être tranchée par un duel à temps égal.

## Chronologie

1. **Diagnostic** — `small_res3` plafonnait au niveau de `nano` malgré 40 M positions.
   Cause probable : tête de valeur à un seul canal, contexte global placé en fin de tronc.
2. **Tuning** (5 M × 4 époques, 6 runs) — recette retenue : `lr 3e-3`, `wdl_weight 1.0`,
   warmup 0,5 époque, AdamW sans decay sur biais/BatchNorm. 40,29 % / 83,60 %.
   Gain structurel mesuré : **+2,0 pt de top-1 et +6,0 pt de WDL** (témoin v1 : 38,28 % / 77,75 %).
3. **Criblage** (10 M × 4 époques, 6 architectures) — `res8_64` 43,69 %, `res6_64` 43,03 %,
   `res6_56` 42,43 %, `res5_64` 42,39 %, `ib6_64` 40,64 %, `nano_ib48` 38,71 %.
   Deuxième graine : `res8` 42,42 %, `res6` 42,02 % → l'écart (0,53 pt) reste sous le bruit
   de graine (1,0 à 1,3 pt) ; `res8_64` retenu pour sa capacité à budget long.
4. **Run final** (20 M × 24 époques, RTX 2000 Ada) — 47,53 % de top-1 en validation à la
   dernière époque, WDL 88,13 %, courbe encore ascendante. Entraînement et validation
   restent confondus : aucun surapprentissage.
5. **Évaluation externe** — 100 000 positions d'un tar jamais utilisé (20240405) : 48,94 % / 87,77 %.
   ONNX de 2,68 Mo vérifié à 50,06 % sur 5 000 positions.

## Budget

| Poste | Coût |
| :--- | ---: |
| Tuning + criblage (A40, 4 h 35) | 2,70 $ |
| Deux pods créés sans port SSH | 0,13 $ |
| Run final (RTX 2000 Ada, 5 h 46) | 1,39 $ |
| Pod d'export ONNX | 0,05 $ |
| **Total** | **4,27 $** |
| Solde restant | 1,01 $ |

## Leçon de coût

La RTX 2000 Ada (0,24 $/h) tient **21 860 positions/s** contre 31 000 sur l'A40 (0,59 $/h),
soit **42 % moins cher par position**. Pour ces réseaux de moins d'un million de paramètres,
le GPU haut de gamme est un mauvais achat : le débit suit la taille du modèle, pas la carte.

## Fichiers

- `1_run_final.png` — courbes des 24 époques.
- `2_tuning.png` — les six configurations de tuning.
- `3_criblage.png` — les six architectures, deux graines pour les finalistes.
- `4_compromis.png` — force contre latence.
- `history.jsonl` — courbes brutes.
- `../run_small_res8_64/` — `best.pt`, `last.pt`, ONNX, journal d'entraînement.
