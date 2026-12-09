# Plan — palier `large` pour l'évaluation hors ligne

## Objectif

Un réseau **qui n'a pas à jouer au temps** : il sert à analyser des parties hors ligne, à
annoter des positions et à servir de juge de qualité pour les autres paliers. La contrainte
de latence disparaît (plafond de confort : 50 ms par position sur un cœur, soit 20 positions
par seconde), et le critère de classement devient **la qualité par dollar d'entraînement**.

Critères de succès, fixés d'avance :

| mesure | seuil d'adoption |
| :--- | :--- |
| top-1 externe (250 k positions, tar jamais vu) | **≥ 52 %** (contre 48,59 % pour `medium`) |
| exactitude WDL | **≥ 89,5 %** (contre 88,15 %) |
| ECE de calibration | **≤ 0,5 %** par classe |
| latence CPU, 1 cœur | **≤ 50 ms** par position |

En dessous de 52 %, le palier reste une expérience documentée, pas un outil.

## Ce que la levée de contrainte change

À 1 s/coup, la gamme était plafonnée par les nœuds : `medium` (1,31× moins de nœuds) n'a rien
apporté, `large` aurait été à 2,13× moins. Ici, plus personne ne compte les nœuds. Ce qui
compte :

- **la capacité et les données** — un réseau de 5 à 18 M de paramètres sur 20 M de positions
  répéterait l'erreur du `medium` (sous-entraîné). Il faut **40 M de positions** pour le run
  final ;
- **le coût d'entraînement**, qui devient le vrai plafond : 288 à 423 MMAC par position contre
  39 pour `small`, soit 7 à 11 fois plus cher par échantillon ;
- **l'exportabilité** : le réseau doit sortir en ONNX et tourner dans le moteur, sinon il ne
  sert à rien.

## Candidats, mesurés sur le VPS

Mesure du 7/12 après la phase 0 : modèles réels, export ONNX (opset 17), onnxruntime, un
fil, minimum de 60 passes, chaque modèle mesuré dans un processus isolé. Les MAC sont comptés
par crochets (convolutions, couches denses **et** attention complète : projections, scores,
valeurs) et recoupés à la main.

| candidat | params | MMAC | ms/pos | pos/s | MMAC/ms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `small_res8_64` (référence prod) | 0,69 M | 39,0 | 1,19 | 840 | 32,8 |
| `m_res12_64` (référence medium) | 0,99 M | 57,9 | 1,92 | 521 | 30,1 |
| `l_res16_128` | 4,90 M | 304 | 10,72 | 93 | 28,4 |
| `l_hyb_8res_2att_192` | 6,42 M | 403 | 13,95 | 72 | 28,9 |
| `l_vit_stem_d256_l8` | 6,46 M | 423 | 14,81 | 68 | 28,6 |
| `l_vit16_d384_l10` | 18,49 M | 288 | 13,96 | 72 | 20,6 |

Trois constats qui orientent le plan :

1. **Les MAC prédisent bien la latence entre architectures** : 28 à 29 MMAC/ms pour le CNN,
   l'hybride et le ViT à 64 jetons. La seule exception est le ViT à 16 jetons (20,6) : ses
   matrices de 16×16 sont trop petites pour remplir les cœurs. Ce n'est donc pas le type de
   bloc qui coûte, c'est le nombre de jetons.
2. **À taille égale, le ViT coûte plus cher que le CNN** : 423 MMAC contre 304 pour 4,90 M de
   paramètres, soit +39 % de calcul et +38 % de latence. Il faudra donc qu'il fasse mieux que
   le CNN en qualité pour valoir son prix — c'est justement la question que le criblage pose.
3. **La capacité peut être presque gratuite** : le ViT de 18,49 M de paramètres ne coûte que
   288 MMAC, moins que le CNN de 4,90 M, parce qu'il ne traite que 16 jetons au lieu de 64.
   C'est le plus gros modèle **et** le moins cher à entraîner par échantillon ; il paie son
   inefficacité (20,6 MMAC/ms) et son risque de sur-apprentissage.

Les quatre candidats tiennent largement sous le plafond de 50 ms : 11 à 15 ms, soit 68 à
93 positions par seconde. Une partie de 80 coups s'annote en une seconde.

## Les candidats

1. **`l_res16_128`** — CNN profond, témoin. 4,90 M, 304 MMAC, 10,7 ms. S'il gagne, la
   conclusion est que l'architecture n'était pas le problème.
2. **`l_hyb_8res_2att_192`** — tige 3×3 vers 192 canaux, 8 blocs résiduels, puis 2 blocs
   d'attention sur les 64 jetons. 6,42 M, 403 MMAC, 14,0 ms. L'hybride garde la localité du
   CNN et ajoute les relations à longue portée.
3. **`l_vit_stem_d256_l8`** — ViT avec **tige 3×3** (et non un patch 1×1) : la convolution
   d'entrée encode le voisinage immédiat, l'attention fait le reste. 6,46 M, 423 MMAC, 14,8 ms.
   C'est le candidat « ViT propre » du plan.
4. **`l_vit16_d384_l10`** — patch 2×2, 16 jetons, d=384, 10 couches, remontée 8×8 par
   convolution transposée. 18,49 M, 288 MMAC, 14,0 ms. Le plus gros, le moins cher à entraîner,
   et celui qui teste si la capacité paie quand le temps ne compte plus.
5. ~~`l_vit_stem_d256_l8`~~ — **écarté en P1** : 2 842 pos/s à l'entraînement, le plus lent des
   cinq, pour la même latence d'inférence que l'hybride. Il reste dans `arch_v3.py` comme témoin
   d'architecture, mais il ne consomme plus de GPU.

Têtes inchangées : politique bilinéaire et valeur WDL + MLH de la gamme v3, pour que la
comparaison porte sur le tronc seul et que l'export reste trivial.

## Données

**40 M de positions** pour le run final, soit 20 tars de `test80` (42 Go de tar, 54 Go une fois
converties — 1 353 octets par position, mesuré). Plus besoin du volume réseau :
`scripts/prep_large.py` télécharge et convertit sur le disque du pod, tar supprimé après
conversion — 55 minutes pour les 22 tars. Le disque du pod doit faire 80 Go (54 Go de shards,
le tar en cours, le manifeste), ce qui coûte quelques dizaines de cents pour la durée de la
mission.

Le découpage est **temporel** : entraînement d'avril à novembre 2024 (20 tars), sélection le
8 décembre, validation le 20 décembre. Aucun recouvrement, et le tar d'évaluation externe
(20240405-0017) n'est jamais touché.
Le criblage garde **10 M de positions et 4 époques**, la règle tirée du 02/12 : à moins de
10 M, la capacité ne paie pas encore et le criblage favorise mécaniquement les petits réseaux.

Le jeu externe de 250 000 positions (tar 20240405) est déjà sur le volume et sert de juge.
Pour éviter le biais du `medium` — `best.pt` choisi vingt fois sur les mêmes shards de
validation —, le run final utilise **trois jeux** : entraînement, sélection (5 shards dédiés,
jamais utilisés pour le rapport), et validation (5 autres). Le chiffre publié est celui du
jeu externe, pas de la validation.

## Déroulé

| phase | où | durée | coût |
| :--- | :--- | :--- | ---: |
| **P0** ~~implémenter les blocs `vit` et `hybrid`~~ **fait le 7/12** : `VitBlock`, champs `vit_*` de `V3Config`, 4 presets, tests, export ONNX vérifié (écart 1e-10), `bench_arch` sur les 4 finalistes | VPS | 1 h 30 | 0 $ |
| **P1** ~~mesurer le débit d'entraînement réel~~ **fait le 7/12** sur un L4 (les cartes Ada étaient en rupture, le volume réseau refusait tout pod) : 2 842 à 5 813 pos/s selon le candidat | pod | 39 min | 0,35 $ |
| **P2** ~~préparation (7 tars) puis criblage~~ **fait les 7-8/12** : `l_hyb_8res_2att_192` 48,79 % sur deux graines, `l_res16_128` 48,19 %, `l_vit16_d384_l10` 31,79 % ; 200 M d'échantillons en 4 h 15 | pod A40 (0,59 $/h) | 5 h 57 | 4,78 $ (dont 1,27 $ perdus) |
| **P3** run final du vainqueur `l_hyb_8res_2att_192` : 22 tars, 40 M × 10 époques, trois jeux séparés — **lancé le 8/12** sur une 3090 communautaire (0,22 $/h, 12 918 pos/s, reprise sur `last.pt`) | pod | ~11 h | ~2,5 $ |
| **P4** évaluation externe + calibration (même protocole que `medium`) | pod | 40 min | 0,15 $ |
| **P5** duel de profondeur : 200 parties à 10 s/coup contre `small` (facultatif, il ne décide pas de l'adoption) | VPS | 6 h | 0 $ |
| **P6** outil d'analyse PGN + rapport + figures | VPS | ~2 h | 0 $ |

**Criblage du 8/12** — top-1 sur 200 000 positions de sélection (10 M × 4 époques) :

| variante | graine 0 | graine 1 | moyenne | WDL | paramètres |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `l_hyb_8res_2att_192` | 48,67 % | 48,91 % | **48,79 %** | 88,5 % | 6,42 M |
| `l_res16_128` | 48,38 % | 48,00 % | 48,19 % | 88,0 % | 4,90 M |
| `l_vit16_d384_l10` | 31,79 % | — | — | 81,6 % | 18,49 M |

L'écart de 0,6 point entre l'hybride et le CNN est du même ordre que le bruit de graine, mais il
tient sur les deux graines. Le ViT de 18,5 M paramètres s'effondre : à 10 M de positions, sa
capacité n'a pas de quoi s'entraîner. Le run final part donc sur l'hybride, le seul candidat dont
l'attention ne coûte pas de qualité.

Débits mesurés en P1 (L4, 0,69 $/h, lot de 4 096, 8 fils de chargement, 40 lots) :

| modèle | pos/s | criblage 240 M | run final 400 M | à 0,28 $/h |
| :--- | ---: | ---: | ---: | ---: |
| `small_res8_64` (référence) | 7 633 | 8,7 h · 6,0 $ | 14,6 h · 10,0 $ | 4,1 $ |
| `l_res16_128` | 5 813 | 11,5 h · 7,9 $ | 19,1 h · 13,2 $ | 5,4 $ |
| `l_hyb_8res_2att_192` | 4 678 | 14,3 h · 9,8 $ | 23,8 h · 16,4 $ | 6,7 $ |
| `l_vit_stem_d256_l8` | **2 842** | 23,5 h · 16,2 $ | 39,1 h · 27,0 $ | 11,0 $ |
| `l_vit16_d384_l10` | 4 724 | 14,1 h · 9,7 $ | 23,5 h · 16,2 $ | 6,6 $ |

Trois conséquences :

1. **Le ratio de MAC exagérait le surcoût** : 1,3 à 2,7 fois plus cher par échantillon que
   `small`, pas 7 à 11 fois. La raison est que `small` est limité par le chargement des données
   (1,8 TFLOPS effectifs sur 30 disponibles), pas par le calcul.
2. **Le ViT à 64 jetons est éliminé** : le plus lent en entraînement (2 842 pos/s) *et* le plus
   lent en inférence (14,8 ms). Son avantage de MAC ne s'est pas traduit sur GPU : l'attention
   de torch 2.4 n'est pas optimisée pour ces formes. Il sort du criblage.
3. **Le prix de la carte compte plus que tout le reste** : la même mission coûte 21 à 26 $ sur
   un L4 et 9 à 11 $ sur une RTX 4000 Ada à débit comparable.

Budget révisé, avec trois candidats (CNN, hybride, ViT à 16 jetons) :

| | L4 (0,69 $/h) | Ada 0,28 $/h |
| :--- | ---: | ---: |
| criblage : préparation (7 tars, 20 min) + 200 M d'échantillons | 8,0 à 8,8 $ | 3,2 à 3,6 $ |
| run final : préparation (22 tars, 55 min) + 400 M d'échantillons | 16,2 à 17,5 $ | 6,6 à 7,2 $ |
| évaluations, mesures | 0,3 $ | 0,3 $ |
| **total** | **25 à 27 $** | **10 à 11 $** |

La préparation des données, mesurée le 7/12 : LC0 limite le débit **par connexion** (1,56 Mo/s),
mais les connexions s'additionnent — 12,5 Mo/s à huit, soit 13 000 positions par seconde, près
de trois fois le débit d'entraînement. La conversion tourne à 2 300 positions/s par cœur et se
parallélise trivialement (un tar, un processus). En recouvrant les deux, 22 tars (42 Go, ~44 M
de positions) se préparent en **55 minutes** : c'est le téléchargement qui commande, pas la
conversion.

Le streaming en direct, lui, est écarté : dix époques sur 40 M de positions demanderaient
380 Go de téléchargement, et un membre `.gz` ne se déplace pas — impossible de relire une
position au milieu sans redécompresser depuis le début. Le préchargement pipeliné est à la
fois plus simple et plus rapide.

`scripts/prep_large.py` fait ça : téléchargements et conversions en parallèle, un dossier par
tar, shards renommés à la conversion, tar supprimé ensuite, `manifest.json` en sortie. Il tourne
sur le pod comme sur le VPS, et reprend là où il s'est arrêté (marqueur `.done` par tar).

La version économe divise par deux les données du run final (20 M au lieu de 40 M). Pour le
ViT à 16 jetons et ses 18,49 M de paramètres, c'est le choix risqué — une position pour un
paramètre, c'est le sur-apprentissage assuré. S'il gagne le criblage, il faudra payer le
complet ; pour le CNN ou l'hybride, 20 M restent défendables.

Deux leviers restent, et un seul compte vraiment :

- **la carte** : à débit comparable, une RTX 4000 Ada à 0,28 $/h divise la facture par 2,5
  contre un L4 à 0,69. C'est de loin le premier levier, et il dépend de la disponibilité, pas
  du plan ;
- **le 4090** : environ 2,4 fois plus rapide pour 2,9 fois le prix, donc le coût ne bouge pas,
  seul le délai change.

## L'outil qui rend le réseau utile

Un réseau d'analyse sans outil d'analyse ne sert à rien. P6 ajoute `bench/analyse_pgn.py` :

- lit un PGN, sort pour chaque coup joué le WDL évalué, le meilleur coup du réseau et son
  écart de WDL avec le coup joué ;
- signale les gaffes (perte de WDL > 10 points) avec le coup suggéré ;
- tourne en 20 à 50 positions par seconde, donc une partie de 80 coups en 2 à 4 secondes.

C'est ça, le livrable : pas un joueur, un annotateur.

## Règles de décision

- Le vainqueur du criblage est celui qui a le meilleur top-1 sur le **jeu de sélection**,
  moyenné sur deux graines ; à moins de 0,5 point, le moins cher à entraîner.
- Adoption comme outil d'analyse si les quatre seuils du tableau initial sont tenus sur le
  jeu externe.
- Si aucun candidat n'atteint 52 %, le plan s'arrête et le rapport conclut que la capacité
  n'est pas le levier — on aura dépensé 10 à 20 $ pour le savoir, au lieu de 30 $.
- **Pas de palier `large` pour le bot à 1 s/coup** : c'est acté, ce plan ne le réintroduit pas.

## Risques

- **Le sur-apprentissage** : 17,87 M de paramètres pour 40 M de positions, c'est un paramètre
  pour deux positions — le minimum acceptable. Le jeu de sélection séparé est là pour le voir,
  pas pour le masquer. C'est le principal risque d'échec du plan.
- **L'export ONNX de l'attention** : le convertisseur a déjà échoué sur de très petits
  réseaux (`axes_input_to_attribute`) ; les blocs d'attention ajoutent des `MatMul` et des
  `Softmax`, à valider en P0 avant tout entraînement.
- **Le volume réseau bloque la création de pods** (constaté le 7/12) : toute demande avec
  `--network-volume-id` échoue (« no instances available ») alors que la même sans volume
  démarre en deux minutes, et cela pour toutes les cartes d'EU-RO-1. P1 a donc tourné sans
  volume, en reconstruisant 1,1 M de positions depuis un tar (25 min). P2 et P3 ne comptent plus
  dessus : `scripts/prep_large.py` prépare les shards sur le disque du pod en 55 minutes pour
  les 22 tars, et le volume n'est plus qu'un confort s'il redevient montable.
- **L'inefficacité du ViT à 16 jetons** : 20,6 MMAC/ms contre 28,4 pour le CNN et 28,6 pour le
  ViT à 64 jetons. Ses matrices de 16×16 remplissent mal les cœurs. À 14 ms par position, c'est
  acceptable pour de l'analyse, mais c'est le candidat qui paie le plus cher sa capacité.
- **Le piège du `medium`** : ne pas conclure sur la validation. Le chiffre qui compte est
  l'externe, et il est mesuré une seule fois, à la fin.

## Ce que ça rapporte, même en cas d'échec

Un jeu de mesures d'architectures à grande taille sur des données d'échecs réelles, la preuve
(ou la réfutation) que l'attention apporte quelque chose à cette échelle, un annotateur de
parties calibré, et une correction méthodologique — sélection séparée de la validation — qui
profite à tous les paliers suivants.
