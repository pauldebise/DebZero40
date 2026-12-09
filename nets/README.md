# Réseaux

Trois générations cohabitent dans ce dossier. Une seule est active : la v3.

## v1 — Keras, 12 plans (historique)

`v1/N1_6x64`, `v1/N1_10x64`, `v1/N1_12x128`, `v1/N1_15x256` : les premiers réseaux,
entraînés sous Keras et exportés en fp32, fp16 et int8. Le moteur actuel attend 17 plans,
ces réseaux ne sont donc plus chargeables par `src/engine`. Conservés pour l'histoire des
mesures ; le fp32 de `N1_6x64` est un pointeur LFS incomplet (132 octets), utiliser fp16
ou int8 si l'on veut rejouer un bench.

## v2 — PyTorch, 17 plans (historique)

`v2/nano_fp32.onnx`, `v2/nano_full_fp32.onnx`, `v2/small_fp32.onnx` et
`v2/run_full/` (checkpoints et historiques). La génération nano v2, remplacée par la v3.
Conservée pour comparaison ; ne pas réutiliser pour un nouveau run.

## v3 — PyTorch, 17 plans (génération active)

| fichier | rôle | taille |
| :--- | :--- | ---: |
| `nano_ib48.onnx` | nano v3, référence de vitesse | 0,5 Mo |
| `nano_ib48_40m.onnx` | nano v3, 40 M de positions | 0,5 Mo |
| `nano_ib48_soup.onnx` + `.pt` | moyenne de poids best/last (α = 0,5) | 0,5 Mo |
| `small_res3_40m.onnx` | criblage small v3 | 0,8 Mo |
| `medium_m_res12_64.onnx` | palier medium, non adopté | 4,0 Mo |
| `large_l_hyb_8res_2att_192_best.onnx` | palier large hors ligne, meilleur top-1 externe (53,35 %) | 26,1 Mo |
| `run_clean/` | checkpoints et historique du nano v3 | — |

Le réseau **déployé** n'est pas dans ce dossier : c'est
`docs/mesures/run_small_res8_64/small_res8_64_best.onnx`
(md5 `43d3ddb9b3503afd4c9df63043d788f7`), copié en `default-net.onnx` dans la stack du bot.
