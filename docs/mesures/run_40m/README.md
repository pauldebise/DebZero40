# Run duo 40 M — small_res3 + nano_ib48

Pod `debzero-40m-duo` (`rji8mjuv9uwbzw`), NVIDIA A40 à 0,59 $/h, créé le
2026-12-01 à 17:04 UTC. Travail terminé le 2026-12-02 à 02:49:40 UTC
(`ALL DONE`), pod supprimé par `runpod-watch` à 03:06 UTC après 10 h 01.

## Données

- 800 shards / 40 M positions (20 fichiers `test80` du 2024-04-02, filtre
  `--min-visits 100`), 795 shards d'entraînement + 5 de validation
  (250 000 positions).
- Évaluation externe : 100 000 positions du tar `20240402-0017`, jamais
  utilisé à l'entraînement.

## Résultats

### Validation (250 k positions)

| modèle | époques | meilleure époque | top-1 | WDL | perte politique | perte totale |
|---|---|---:|---:|---:|---:|---:|
| `small_res3_40m` (0,19 M params) | 16/16 | 16 | 42,92 % | 86,86 % | 2,1918 | 3,2374 |
| `nano_ib48_40m` (0,11 M params) | 10/16 (arrêt anticipé) | 5 | 40,87 % | 84,10 % | 2,2243 | 3,3387 |
| `clean_nano_ib48` (référence 20 M) | 16/16 | 12 | 42,04 % | 86,24 % | 2,1897 | 3,2381 |

`small_res3_40m` atteint à l'époque 16 : 42,92 % de top-1 et 86,86 % de WDL,
soit le même niveau que la référence `clean_nano_ib48` (42,98 % / 85,71 %)
malgré une architecture deux fois plus grosse.

### Évaluation externe (100 k positions, 20240405-0017)

| modèle | top-1 | WDL | inférence CPU |
|---|---:|---:|---:|
| `small_res3_40m` | **43,33 %** | **85,85 %** | 0,46 ms/pos |
| `nano_ib48_40m` | 40,98 % | 82,75 % | 0,96 ms/pos |

Contrôle local sur les shards reconstruits : `small_res3` 43,57 % / 85,98 %,
`nano_ib48` 41,43 % / 83,41 % — écarts inférieurs à 0,5 point, dus à la
reconstruction du jeu externe (100 438 lectures contre 100 462 sur le pod).

## Coût

- Facturation Runpod : 4,1569 $ (01/12) + 1,5150 $ (02/12) = **5,67 $**.
- Durée de vie du pod : 10 h 01 ; entraînement effectif : 4,21 h (small) +
  2,82 h (nano), plus 2 h 34 de préparation des données.

## Artefacts

Présents dans ce dossier :

- `small_res3_40m/` et `nano_ib48_40m/` : `best.pt`, `best_combined.pt`,
  `best_wdl.pt`, `best_policy.pt`, `last.pt`, `history.jsonl`, `ext_eval.txt`,
  `ext_eval_local.txt`, `*_40m.onnx` ;
- `duo.log` (journal complet du pod) ;
- `courbes_40m.png` (validation comparée à la référence 20 M).

Les deux ONNX sont aussi copiés dans `nets/v3/` (`small_res3_40m.onnx`,
`nano_ib48_40m.onnx`). Ils ont été ré-exportés localement depuis `best.pt`
avec `src.train.export_onnx` (opset 17) : tailles identiques au journal du pod
(0,79 et 0,48 Mio) et vérification `onnxruntime` OK.

## Manquants

`runpod-watch` a supprimé le pod avant ce contrôle et sa liste blanche
d'archivage ne prenait que `best*/last.pt` : les `epoch_*.pt` (model soup) et
les deux shards `.npz` externes n'ont pas été rapatriés. La liste blanche du
chien de garde a été élargie (`*.onnx`, `epoch_*.pt`, `*.txt`) pour les
prochains runs. Les deux shards externes ont été reconstruits depuis le tar
Lichess d'origine dans `data/ext_20240405/` (100 000 positions, 99,56 %
d'acceptation) et l'évaluation externe a été rejouée localement pour contrôle
(`ext_eval_local.txt`).

## Suite

1. Duels au temps égal (200 parties) sur le VPS contre la production.
2. Test model soup limité à `best.pt` + `last.pt` (les checkpoints d'époque
   sont perdus).
