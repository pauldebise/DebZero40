# Run `large` — 9 décembre 2026

Réseau d'analyse hors ligne, sans contrainte de temps : le critère est la qualité par dollar
d'entraînement, pas la force à la pendule. Run final sur 40 M de positions LC0, architecture
`l_hyb_8res_2att_192`, 6,42 M paramètres.

## Verdict

| mesure | seuil fixé | résultat | |
| :--- | ---: | ---: | :--- |
| top-1 externe (250 k positions) | ≥ 52 % | **53,35 %** | ✅ |
| exactitude WDL externe | ≥ 89,5 % | 89,45 % | ❌ à 0,05 pt |
| ECE de calibration | ≤ 0,5 % par classe | 1,27 / 0,72 / 1,65 % | ❌ |
| latence CPU, 1 cœur | ≤ 50 ms | **16,0 ms** sur le VPS (2,75 ms sur le pod) | ✅ |

Le seuil de qualité est franchi de 1,35 point ; la WDL manque le sien de 0,05 point, dans
le bruit de mesure. La calibration, elle, échoue franchement : l'ECE vaut 1,27 % pour la
victoire, 0,72 % pour la nulle et 1,65 % pour la défaite, contre 0,5 % demandé.

## Le run

- **Données** : 22 tars LC0 `test80` de 2024, découpage temporel par tar entier —
  39 908 154 positions d'entraînement, 2 M de validation, 2 M de sélection, et un tar
  externe jamais vu (`20240405`) pour l'évaluation finale.
- **Architecture** : tige 3×3 vers 192 canaux, 8 blocs résiduels, puis 2 blocs d'attention
  sur les 64 jetons. 6,42 M paramètres, 403 MMAC, 14,0 ms par position sur un cœur.
- **Recette** : 10 époques, lots de 4 000, learning rate cosine de 3·10⁻³ à 7·10⁻⁴,
  400 M de passages au total.
- **Calcul** : 15 h 42 d'entraînement effectif sur une RTX 3090 communautaire ; 21 h 40 de
  pod en tout, préparation et évaluation comprises.
- **Incident** : la validation de la première tentative est morte en OOM (trop de shards en
  cache) ; le run a été relancé avec `max_cached_shards=1`. L'époque 6 porte la reprise et
  dure 2,34 h au lieu de 1,57 h en moyenne.
- **Export** : l'exporteur Dynamo échoue sur le pod pour l'attention
  (`aten::_native_multi_head_attention`) ; l'ONNX a été réexporté sur le VPS depuis `best.pt`
  en opset 18, 26,1 Mo, sans fichier de poids externe.
- **Parité** : vérifiée sur 1 000 positions réelles — écart maximal 2,5·10⁻⁶ sur la policy et
  2,1·10⁻⁶ sur la WDL, 100 % d'accord sur le top-1. Sur les 20 000 premières positions
  externes du VPS, l'ONNX reproduit 53,87 % de top-1 et 88,10 % de WDL ; l'écart WDL avec les
  250 000 positions du pod (89,45 %) vient de l'échantillon, pas de l'export.

## Courbes

![Courbes d'entraînement](mesures/rapport_large_2026-12-09/1_courbes_large.png)

La perte de politique descend encore à l'époque 10 (1,945 en validation), le top-1 de
validation finit à 53,39 % et l'exactitude WDL à 89,64 %. Le réseau n'est pas saturé : la
courbe d'entraînement reste 1,3 point au-dessus de la validation, sans décrochage de
surapprentissage. La bande grise rappelle où se situaient `small` et `medium` en externe
(48,6 à 48,9 %) ; l'étoile verte est l'évaluation externe à 53,35 %, à 0,04 point de la
validation.

![Progression et coût](mesures/rapport_large_2026-12-09/2_progression_cout.png)

Le gain reste régulier : environ 0,5 point de top-1 par époque sur les six dernières, sans
plateau visible. Les quatre dernières époques rapportent encore 2,2 points pour 6,2 h de
calcul — le réseau est sous-entraîné, pas fini. Allonger le run paierait, à 1,5 h par époque.

![Comparaison des paliers](mesures/rapport_large_2026-12-09/3_paliers.png)

`large` dépasse le seuil de 52 % avec 53,35 %, contre 48,94 % pour `small` et 48,59 % pour
`medium`. La WDL termine à 89,45 %, soit 0,05 point sous le seuil de 89,5 % fixé dans le
plan. Attention à la comparabilité : `small` a été évalué sur 100 000 positions, `medium` et
`large` sur 250 000 du même tar externe.

## Calibration

![Calibration WDL](mesures/rapport_large_2026-12-09/7_calibration_wdl.png)

L'ECE dépasse le seuil sur les trois classes : 1,27 % pour la victoire, 0,72 % pour la nulle,
1,65 % pour la défaite. Le biais est directionnel : le réseau prédit en moyenne 24,3 % de
défaites pour 22,6 % observées, et 18,1 % de victoires pour 19,4 % observées — il est
systématiquement pessimiste. La nulle est bien centrée (57,6 % prédits contre 58,0 %
observés) mais mal répartie localement. La perte par phase croît avec le nombre de pièces
(0,14 en finale, 0,91 en ouverture) : c'est de l'incertitude, pas un défaut de calibration.

Conséquence pratique : pour annoter des positions, utiliser le top-1 de la politique et non
les probabilités WDL brutes ; si un seuil de confiance est nécessaire, recalibrer la tête
(température ou isotonique) avant usage.

## Duel au temps égal

200 parties à 1 000 ms par coup, 100 ouvertures aléatoires de 6 demi-coups jouées deux fois
avec couleurs inversées, 3 parties en parallèle, `nice 10`, bot de production en ligne et en
partie pendant tout le duel. Référence : `small_res8_64`, le réseau déployé
(md5 identique à `default-net.onnx`).

| | large (candidat) |
| :--- | ---: |
| Score | **46,2 %** (IC95 : 40,0 – 52,5) |
| Écart Elo | −26 (−70 à +17) |
| Victoires / nulles / défaites | 73 / 39 / 88 |
| Avec les Blancs | 55,5 % |
| Avec les Noirs | 37,0 % |
| Nœuds par coup | 34 contre 197 pour `small` (5,8× moins) |
| Longueur moyenne | 114 demi-coups (max 276) |
| Incidents | 0 crash, 0 coup illégal ; 4 parties de 7 à 9 coups |

![Score cumulé](mesures/rapport_large_2026-12-09/4_duel_score.png)

L'intervalle de confiance recoupe 50 % dès la 7ᵉ partie et ne le quitte plus : à 200 parties,
on ne peut pas conclure à une différence. Le score noir (37,0 %) est le plus proche de ce que
voit la production, une partie sur deux.

![Bilan par couleur](mesures/rapport_large_2026-12-09/5_duel_bilan.png)

![Nœuds par coup](mesures/rapport_large_2026-12-09/6_duel_noeuds.png)

Le point important n'est pas le score, c'est le prix : `large` ne se distingue pas
statistiquement de `small` en cherchant **5,8 fois moins de nœuds**. Sa qualité par nœud est donc très
supérieure — c'est exactement ce qu'on demande à un réseau d'analyse hors ligne, où l'on
paie des millisecondes par position et non des nœuds par coup. À 1 s/coup, il reste un
candidat de production médiocre : 34 nœuds par coup contre 197 pour `small`.

## Coût

Facturation Runpod réelle : **5,13 $** (4,77 $ de GPU + 0,36 $ de disque), pour 21 h 40 de
pod. À comparer aux 4,78 $ du criblage `large` et aux 2,26 $ du run `medium`.

## Ce qu'il faut retenir

- **La capacité paie quand le temps ne compte plus.** +4,4 points de top-1 externe contre
  `small`, +1,3 point de WDL, pour 9 fois plus de paramètres et 10 fois plus de calcul par
  position. C'est le premier palier qui bat nettement `small` en qualité.
- **Le goulot est la recherche, pas le réseau.** Le duel le montre : à temps égal, un réseau
  5,8 fois plus économe en nœuds ne compense pas sa lenteur d'évaluation. Pour la production,
  le levier reste le MCTS.
- **Ne pas supprimer le pod avant la calibration.** L'ECE était un critère du plan ; les
  shards sont partis avec le pod. La leçon est déjà dans le journal : exporter l'ONNX et
  faire toutes les évaluations gratuites avant de marquer le run terminé.
- **La WDL n'est pas calibrée.** ECE de 1,3 à 1,7 % contre 0,5 % demandé, avec un biais
  pessimiste (24,3 % de défaites prédites contre 22,6 % observées). La précision reste bonne,
  mais les probabilités ne s'utilisent pas telles quelles.
- **L'export de l'attention impose Dynamo**, et Dynamo échoue sur cette version de PyTorch
  pour `_native_multi_head_attention` ; garder le `.pt` et réexporter sur le VPS est la
  parade.

## Fichiers

- `mesures/rapport_large_2026-12-09/history.jsonl` — historique des 10 époques, copié de l'archive du pod.
- `mesures/rapport_large_2026-12-09/figures.py` — les trois figures d'entraînement.
- `mesures/rapport_large_2026-12-09/duel_figures.py` — les trois figures du duel.
- `mesures/rapport_large_2026-12-09/calibration_figure.py` — la figure de calibration.
- `mesures/calibration_wdl_large.json` — audit complet de la WDL (ECE, fiabilité, phases).
- `mesures/duel_large_vs_small.json` — résultats bruts des 200 parties.
- `../nets/v3/large_l_hyb_8res_2att_192_best.onnx` — réseau exporté (26,1 Mo, opset 18).
- Archive complète : `~/runpod-archive/debzero-large-p3-ulosxz-20261209-1134/`.
