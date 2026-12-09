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
| 06-07/12 | palier `medium` : criblage 3 candidats (10 M × 4 époques, 2 graines sur les 2 finalistes), run complet `m_res12_64` (20 M × 20 époques), duel 200 parties ; pod RTX 2000 Ada 10 h 06 | 2,26 $ | criblage 44,57 % contre 43,33 % pour le témoin `small` ; run 48,46 % top-1 en validation mais **48,59 % en externe** contre 48,94 % pour `small` ; duel 50,5 % [44,2–56,8], +3 Elo [−40 ; +47], 1,31× moins de nœuds | pas d'adoption : le gain de qualité est exactement mangé par la perte de nœuds. À cette échelle, ajouter de la capacité ne se paie plus |
| 07/12 | phase 0 du palier `large` hors ligne : blocs d'attention (`VitBlock`), tronc hybride, 4 presets, tests et export ONNX | 0 $ | 4 architectures exportées sans erreur (écart torch/ONNX ≤ 1e-10) : `l_res16_128` 4,90 M / 304 MMAC / 10,7 ms, `l_hyb_8res_2att_192` 6,42 M / 403 / 14,0, `l_vit_stem_d256_l8` 6,46 M / 423 / 14,8, `l_vit16_d384_l10` 18,49 M / 288 / 14,0 | les MAC prédisent la latence d'une architecture à l'autre (28 à 29 MMAC/ms), sauf le ViT à 16 jetons (20,6) ; le comptage par crochets du premier jet sous-estimait les ViT d'un facteur 1,5, le budget de mission passe de 15–21 $ à 21–30 $ |
| 07/12 | phase 1 du palier `large` : débit d'entraînement réel des candidats (L4, faute de carte Ada et de volume réseau montable) | 0,35 $ | 5 813 pos/s pour le CNN de 4,9 M, 4 678 pour l'hybride, 4 724 pour le ViT à 16 jetons, 2 842 pour le ViT à 64 jetons, contre 7 633 pour `small` | le surcoût réel d'entraînement est de 1,3 à 2,7 fois, pas 7 à 11 : `small` est limité par le chargement des données, pas par le calcul ; le ViT à 64 jetons est écarté ; le prix de la carte (0,28 contre 0,69 $/h) pèse plus que le choix d'architecture |
| 07/12 | préparation des données du palier `large` : `scripts/prep_large.py` (téléchargement et conversion en pipeline), jeu de 22 tars, découpage temporel | 0 $ | test de bout en bout sur un tar : 1,14 Go téléchargé, 30 000 positions converties en 12 min (11 de réseau), 1 353 octets par position, reprise après interruption et répertoire `fit` vérifiés ; lecture 7 045 pos/s par cœur | le streaming en direct est écarté — dix époques demanderaient 380 Go et un membre `.gz` ne se déplace pas ; le préchargement pipeliné tient en 55 min pour 22 tars, et le volume réseau n'est plus nécessaire |
| 07-08/12 | criblage du palier `large` : 3 candidats à 10 M × 4 époques, 2ᵉ graine sur les 2 finalistes ; deux pods A40 (le premier perdu sur un échec de téléchargement) | 4,78 $ (dont 1,27 $ perdus) | `l_hyb_8res_2att_192` 48,79 % de top-1 sur deux graines (48,67 / 48,91), `l_res16_128` 48,19 % (48,38 / 48,00), `l_vit16_d384_l10` 31,79 % sur une graine ; débits A40 : 12 187 / 9 285 / 9 201 pos/s | l'hybride devance le CNN de 0,6 point — l'ordre de grandeur du bruit de graine, mais il gagne sur les deux ; le ViT de 18,5 M s'effondre faute de données et sort du plan ; l'attention impose l'exporteur dynamo |
| 08-09/12 | run final du palier `large` hors ligne : `l_hyb_8res_2att_192`, 40 M de positions × 10 époques, export ONNX, évaluation externe et calibration ; pod RTX 3090 21 h 40 | 5,13 $ | top-1 externe **53,35 %** (seuil 52), WDL 89,45 % (seuil 89,5), ECE 1,27 / 0,72 / 1,65 % (seuil 0,5), 16,0 ms sur le VPS ; duel 200 parties : 46,2 % [40,0–52,5], −26 Elo [−70 ; +17], 5,8× moins de nœuds (34 contre 197) | premier palier qui bat nettement `small` en qualité (+4,4 pts de top-1) ; la WDL manque le seuil de 0,05 pt et la calibration échoue (biais pessimiste : 24,3 % de défaites prédites contre 22,6 % observées) ; à temps égal, la lenteur annule le gain — réseau d'analyse hors ligne, pas de production |

## Ce que ça a coûté jusqu'ici

Environ **32,5 $** de calcul GPU, pour un réseau qui bat la production de 215 Elo — dont
**7,03 $ perdus** par un pod laissé allumé dix heures après la fin du run clean. Ce poste
inutile représente plus d'un cinquième de la dépense : le chien de garde qui supprime un pod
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
- **Ajouter de la capacité quand le réseau est déjà le poste dominant** : à 0,99 M paramètres,
  +43 % de paramètres achètent +0,9 point de top-1 et 1,31× moins de nœuds au temps égal, soit
  +3 Elo dans le bruit. Le levier est passé du réseau au MCTS (0,55 ms par nœud) : mesurer le
  duel avant de payer un palier plus gros, pas après.
- **Compter les MAC avec des crochets naïfs** : `out.shape[0] * in_features * out_features`
  ne compte qu'un jeton sur soixante-quatre pour une couche dense de transformer, et
  `nn.MultiheadAttention` échappe aux crochets de modules (ses projections sont appelées
  fonctionnellement). Résultat : 5,5 MMAC annoncés pour un ViT qui en coûte 423. Compter
  `out.numel() * in_features`, ajouter un crochet dédié à l'attention (4·E² + 2·T·E par jeton),
  et recouper au moins un modèle à la main.
- **Télécharger huit tars en parallèle** : le serveur de LC0 renvoie des erreurs HTTP/2
  (code 92) et des 5xx (code 22) dès qu'on ouvre huit connexions ; quatre flux en HTTP/1.1
  avec reprises donnent le même débit sans une seule erreur. Un tar perdu arrête la chaîne,
  et le pod tourne alors à vide jusqu'au chien de garde.
- **Se fier au processus curl pour juger d'un téléchargement** : le serveur coupe le débit
  au milieu d'un tar sans fermer la connexion (figé à 1,1 Go, quatre flux à 0,65 Mo/s au lieu
  de 7). Il faut `-C -`, `--speed-limit 50000 --speed-time 60` et un contrôle de taille contre
  le `Content-Length`.
- **Exporter l'attention avec l'exporteur TorchScript** : `aten::_native_multi_head_attention`
  n'a pas de symbole et l'export échoue ; passer par `dynamo=True`, et lui demander
  `external_data=False`, sinon les poids partent dans un fichier `.data` que le bot ne charge pas.
- **Supprimer le pod avant l'évaluation externe** : elle est gratuite sur le VPS mais exige les
  shards du volume et un interpréteur ; sans pod, il faut en rallumer un. La faire tourner
  juste après le run, dans la même chaîne — idem pour l'audit de calibration, qui a dû être
  refait sur les 100 000 positions externes du VPS faute des shards de validation.
