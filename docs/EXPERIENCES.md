# Journal des expériences

Toute expérience qui coûte de l'argent laisse une ligne ici, le jour même, avec son coût
réel et sa conclusion. L'objectif est simple : ne jamais repayer pour un essai déjà fait,
et pouvoir dire à tout moment combien le projet a coûté et ce que ça a rapporté.

Règles :

- une ligne par run payant (pod, GPU, API), jamais un lot ;
- le coût est le coût réel constaté sur la facture Runpod, pas une estimation, sauf mention ;
- la colonne « verdict » dit ce qu'on en retient, pas ce qu'on a fait ;
- les expériences gratuites (local, VPS) sont notées « 0 $ » : elles comptent aussi.

| date | expérience | coût | résultat | verdict |
|---|---|---|---|---|
| 24/11 | nano v2 : entraînement complet + premier duel au temps égal | ~2,5 $ (est.) | 45,8 % contre la production, Elo −30 [−69 ; +9] | perdant, mais la méthode (temps égal, ouvertures appariées) est validée |
| 26/11 | criblage de 6 architectures nano v3, 2 époques, 2 graines | 0,60 $ | res4 33,1 %, ib48 32,9 %, hybride 32,0 %, nano 31,8 %, dense 30,1 %, dense160 29,0 % | les têtes denses sont éliminées ; l'écart entre graines (1,8 pt) dépasse l'écart entre architectures |
| 26/11 | entraînement nano_ib48 complet, 16 époques, 20 M positions | 1,90 $ | top-1 validation 43,75 %, WDL 82,86 % | +7,75 points de top-1 contre le nano v2 |
| 26/11 | duel nano v3 contre production, 200 parties, 1 000 ms/coup | 0,60 $ | 77,5 %, +215 Elo [+169 ; +268] | adopté ; l'avantage de nœuds est inchangé (1,83×), donc le gain vient de l'architecture |
| 26/11 | quantification fp32 / dynamique / statique du nano v3 | 0 $ | 0,48 / 2,69 / 1,39 ms et 43,98 / 29,68 / 5,88 % de top-1 | perdant sur ce processeur (pas de VNNI, convolutions profondes) ; ne pas refaire |
| 26/11 | profilage et optimisation du moteur (Python) | 0 $ | banc : 1,73 -> 1,29 ms/nœud ; conditions réelles : 572 -> 664 nœuds/s (x1,16) | +16 % de nœuds pour zéro euro ; le réseau est désormais le poste dominant |
| 26/11 | duel de vérification moteur ancien/nouveau, 200 parties, même réseau (dont un premier pod raté, image sans SSH) | 1,70 $ | 59,5 % [+67 Elo, IC +27/+108], mais 8 % de nœuds en plus seulement et score inversement corrélé à l'avantage de nœuds | gain réel ~+10 Elo ; le duel à 350 nœuds/coup est trop bruité pour trancher, ne pas refaire à cette taille |
| 27/11 | model soup best/last (α = 0,5) et audit de calibration WDL, 250 k positions de validation (pod CPU de récupération des checkpoints) | ~0,01 $ | top-1 43,42 %, WDL 0,740, exactitude WDL 84,88 %, Brier 0,0835 | domine strictement `last` sur les six métriques ; à valider en duel avant déploiement |
| 27-28/11 | run clean `nano_ib48` : cible MLH, filtre `--min-visits 100`, sélection combinée, 16 époques | 1,94 $ (calcul) + 7,03 $ de pod resté inactif après la fin | top-1 validation 42,98 %, WDL 85,71 %, MAE MLH 51 plies ; époque 16 retenue (0,6441) | pas de gain mesurable sur la validation contre le run du 26/11 ; évaluation externe encore nécessaire. Le pod aurait dû être supprimé à 02 h 00, pas à 12 h 11 |
| 01/12 | criblage v3 « small » : `small` / `small_res3` / `small_res4`, 2 époques, 2 graines, 3 tars test80 (pod A40, 70 min) | 0,69 $ (70 min à 0,59 $/h) | top-1 32,91 / 32,47 / 32,43 % ; perte politique 2,4490 / 2,4643 / 2,4742 ; 0,654 / 0,477 / 0,562 ms sur le VPS, soit 831 / 974 / 899 nps | aucune variante ne dépasse `nano_ib48` (32,9 %, 990 nps) : l'écart entre variantes (≤ 0,48 pt) est plus petit que l'écart entre graines (1,0 à 1,9 pt). À budget court la taille ne paie pas ; si l'échelle small est tentée quand même, c'est `small_res3` |
| 02/12 | criblage « small v2 » : tuning 6 runs (5 M, 4 époques) + 6 architectures (10 M, 4 époques) + 2e graine sur les 2 finalistes, pod A40 4 h 35 | 2,85 $ (dont 0,13 $ de deux pods créés puis supprimés sans port SSH) | tuning : `wdl_weight 1,0` + warmup 0,5 + AdamW propre retenu (40,29 % top-1) ; criblage : res8_64 43,69 %, res6_64 43,03 %, res6_56 42,43 %, res5_64 42,39 %, ib6_64 40,64 %, nano_ib48 38,71 % ; 2e graine : res8 42,42 %, res6 42,02 % | la tête de valeur à 8 canaux + contexte global au milieu valent **+2,0 pt de top-1 et +6,0 pt de WDL** à budget égal (témoin 1 canal : 38,28 %/77,75 %) ; res8_64 devant sur les deux graines mais l'écart (0,53 pt) reste sous le bruit de graine (1,0 à 1,3 pt) ; res8_64 retenu pour le run final, res6_64 documenté comme alternative à −23 % de latence |
| 03/12 | duel `small_res8_64` contre `nano_ib48`, 200 parties à 1 s/coup sur le VPS | 0 $ | 66,0 % [60,0–72,0], +115 Elo [+70 ; +164], 1,72× moins de nœuds ; 79,5 % avec les Blancs contre 52,5 % avec les Noirs | adopté pour la production ; confirme que la qualité par nœud compense la lenteur |
| 03-04/12 | suivi 24 h de `small_res8_64` en production Lichess, 119 parties | 0 $ | 84,0 % de score (Blancs 87,3 %, Noirs 80,8 %) contre 75,0 % pour `nano_ib48` ; +121 Elo bullet, +122 blitz ; 0 pendule, 0 erreur moteur | validé ; l'écart de 9 points n'est pas significatif seul (p ≈ 0,12), c'est le duel qui tranche |
| 05/12 | finales Syzygy 3-4-5 (WDL+DTZ, 290 fichiers, 984 Mo) intégrées au moteur | 0 $ | `best_move` racine 0,7–1,4 ms à chaud, 40–140 ms au premier mmap ; MCTS 6 pièces : ~3 560 nps tables chaudes contre ~3 314 sans, 19–38 feuilles exactes ; KQvK mat en 7 plies, KBNvK en 51, KPvK nulle en 100 demi-coups | le sondage exact est rentable dès que la table est chaude (il remplace l'inférence du réseau sur les feuilles) ; garde de 200 ms sur le premier accès 5 pièces pour ne jamais perdre au temps |

## Ce que ça a coûté jusqu'ici

Environ **19,9 $** de calcul GPU, pour un réseau qui bat la production de 215 Elo — dont
**7,03 $ perdus** par un pod laissé allumé dix heures après la fin du run clean. Ce poste
inutile représente presque la moitié de la dépense : le chien de garde qui supprime un pod
inactif n'est pas une option.
S'y ajoute le volume réseau `debzero-shards` (4 Go), facturé 0,004 $/h en continu. Le poste
le plus rentable n'est pas le GPU : c'est le temps passé à mesurer (duel au temps égal,
criblage à deux graines) qui a évité d'entraîner trois architectures perdantes.

## À ne pas refaire

- **Quantifier cette architecture sur ce processeur** : mesuré, perdant sur les trois plans.
- **Cribler sur une seule graine** : l'écart entre graines (1,8 point de top-1) est du même
  ordre que l'écart entre architectures. Deux graines minimum, sinon on choisit au hasard.
- **Comparer en nœuds égaux** : c'est le temps qui compte pour un bot en ligne.
- **Rapatrier un criblage sans ses checkpoints** : le 02/12, l'archive automatique a pris les
  `history.jsonl` en excluant `*.pt`, puis le pod a été supprimé — les poids du criblage étaient
  perdus, donc impossible d'exporter l'ONNX et de faire l'évaluation externe gratuite qui aurait
  tranché entre deux variantes. Un `best.pt` de 0,7 M paramètres pèse 2,7 Mo : l'inclure dans
  l'archive et exporter l'ONNX **avant** de marquer le run terminé.
