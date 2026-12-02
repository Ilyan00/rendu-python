# Classification des agents Valorant

Le but du projet est de reconnaître quel agent Valorant apparaît sur une petite image. Les images sont les icônes des joueurs sur la minimap, découpées depuis des captures d'écran de parties. Il y a 26 classes, une par agent.

## Le dataset

Au départ j'ai un dataset de détection au format YOLO : des captures d'écran de la minimap, chacune avec un fichier `.txt` qui donne la classe et la boîte de chaque icône.

Le script `prepare_agents.py` transforme ce dataset de détection en dataset de classification :

- pour chaque boîte, on découpe un carré autour de l'icône (2 fois la taille de l'icône, avec un petit décalage aléatoire pour que l'icône ne soit pas toujours parfaitement centrée) ;
- chaque découpe est rangée dans `data/<split>/<AGENT>/`.

```
python prepare_agents.py <dossier du dataset Roboflow>
```

## Exploration du dataset

Script : `explore.py`. Il génère `explore_classes.png`, `explore_tailles.png` et `explore_exemples.png`.

Au total il y a **6933 images** pour **26 agents**.

### Répartition des classes

![Répartition des classes](explore_classes.png)

Le dataset est **très déséquilibré** :

- en train, SOVA a 484 images alors que CLOVE n'en a que 30, soit 16 fois moins ;
- en test, CLOVE, FENIX, GEKKO et REYNA ont moins de 5 images chacun. Le score sur ces classes est donc peu fiable, une seule erreur fait perdre 25 %.

Je n'ai pas rééquilibré les classes (pas de poids dans la loss ni de sur-échantillonnage). Les résultats sont quand même bons, mais c'est une piste d'amélioration.

### Tailles des images

![Tailles des images](explore_tailles.png)

Les images sont toutes carrées (c'est moi qui les découpe comme ça), mais il y a 23 tailles différentes, de 39×39 à 66×66 px, avec une moyenne autour de 50 px. Elles sont toutes redimensionnées en **32×32** pour les modèles. On perd un peu de détail, mais ça reste suffisant pour reconnaître le visage.

### Noms des fichiers

Les noms viennent de l'export Roboflow : `frame_000000_jpg.rf.<hash>_<n>.png`. Il n'y a que **81 noms d'origine différents** pour 6933 images. Par exemple `frame_000000` revient 572 fois, sûrement parce que plusieurs vidéos ont été découpées en frames et que chaque vidéo commence à `frame_000000`. Roboflow a aussi généré plusieurs variantes augmentées de chaque frame (c'est le `rf.<hash>`).

On ne peut donc pas se fier aux noms de fichiers pour savoir si deux images viennent de la même capture. C'est important pour le split (voir plus bas).

### À quoi ressemblent les images

![Exemples par classe](explore_exemples.png)

Ce qu'on remarque :

- l'icône est un petit portrait rond avec un contour vert-turquoise (allié) ou rouge (ennemi). Le modèle doit apprendre le visage et pas la couleur du contour ;
- le fond est la carte, qui change d'une image à l'autre ;
- parfois plusieurs icônes se chevauchent sur la même image, ou une icône de compétence (triangle jaune) se trouve à côté ;
- les images sont floues et certaines ont des pixels parasites (points noirs ou blancs).

## Preprocessing

### Split train / val / test

Les variantes d'une même capture (les augmentations Roboflow) sont presque identiques. Si on les répartissait au hasard, le modèle verrait en test des images quasiment déjà vues en train et le score serait faussé.

Comme les noms de fichiers ne permettent pas de les regrouper, je regroupe les captures qui ont **exactement les mêmes annotations** : ce sont les variantes de la même frame. Le split 70/15/15 se fait ensuite sur ces groupes, pas sur les images (`prepare_agents.py`, seed 42).

En val et en test je ne garde qu'une seule variante par capture, pour que chaque capture ne compte qu'une fois. C'est pour ça que le split final ne fait pas 70/15/15 en nombre d'images :

| Split | Images      |
| ----- | ----------- |
| train | 6023 (87 %) |
| val   | 427 (6 %)   |
| test  | 483 (7 %)   |

### Normalisation

Les pixels sont mis entre 0 et 1, puis normalisés canal par canal (R, G, B) avec la moyenne et l'écart-type calculés **uniquement sur le train**. Les mêmes valeurs sont ensuite appliquées à la val et au test.

### Augmentation (bonus)

Pendant l'entraînement seulement :

- **flip horizontal** une fois sur deux. Un agent retourné reste le même agent, et la flèche du contour qui indique la direction change déjà tout le temps ;
- **crop aléatoire** : on ajoute 4 px de bord (en miroir) puis on recoupe 32×32 au hasard. Ça complète le décalage déjà fait au découpage.

Je n'ai pas mis de changement de couleur, pour ne pas abîmer les couleurs des visages qui aident à reconnaître les agents.

## Benchmark des architectures

Script : `bench.py`. Chaque architecture est entraînée **3 fois avec des seeds différentes** (0, 1, 2), pendant 20 epochs, avec AdamW (lr = 0.001), batch de 32 et la même augmentation. Pour chaque run, je garde le modèle de la **meilleure epoch sur la validation**, et je n'évalue le test qu'une seule fois, à la fin.

Les architectures testées :

- **A · MLP** : réseau sans convolution, qui sert de référence ;
- **B · CNN 2 conv** : le CNN simple de `cnn.py` ;
- **C · CNN 3 conv + BatchNorm** ;
- **D · CNN 3 conv + BatchNorm + Global Average Pooling** à la place de la grosse couche dense ;
- **E · Mini-ResNet** : 3 blocs résiduels ;
- **F1/F2/F3 · ResNet18**, voir la partie transfer learning.

Résultats (moyenne ± écart-type sur les 3 seeds) :

| Archi                            | Paramètres              | Val acc          | Test acc         | Test loss | Entraînement | Inférence    |
| -------------------------------- | ----------------------- | ---------------- | ---------------- | --------- | ------------ | ------------ |
| A · MLP                          | 1,7 M                   | 33,6 ± 0,3 %     | 32,0 ± 0,4 %     | 2,278     | 10 s         | 0,005 ms/img |
| B · CNN 2 conv                   | 1,1 M                   | 90,0 ± 0,3 %     | 87,6 ± 0,8 %     | 0,461     | 14 s         | 0,018 ms/img |
| C · CNN 3 conv + BN              | 625 k                   | 95,7 ± 0,3 %     | 94,5 ± 0,7 %     | 0,267     | 24 s         | 0,023 ms/img |
| D · CNN 3 conv + BN + GAP        | 97 k                    | 96,0 ± 0,3 %     | 94,4 ± 1,1 %     | 0,234     | 29 s         | 0,027 ms/img |
| **E · Mini-ResNet**              | **311 k**               | **98,7 ± 0,3 %** | **96,7 ± 0,7 %** | **0,167** | 34 s         | 0,055 ms/img |
| F1 · ResNet18 ImageNet gelé      | 11,2 M (13 k entraînés) | 72,1 ± 1,0 %     | 67,4 ± 0,9 %     | 1,163     | 30 s         | 0,148 ms/img |
| F2 · ResNet18 ImageNet fine-tuné | 11,2 M                  | 99,0 ± 0,2 %     | 96,4 ± 0,6 %     | 0,224     | 134 s        | 0,158 ms/img |
| F3 · ResNet18 from scratch       | 11,2 M                  | 98,1 ± 0,2 %     | 96,6 ± 0,2 %     | 0,210     | 140 s        | 0,176 ms/img |

(Entraînement sur Mac avec MPS.)

![Courbes du benchmark](bench_archis.png)

![Précision vs nombre de paramètres](bench_params.png)

Ce que j'en retire :

- **Le MLP ne marche pas du tout** (32 %). En aplatissant l'image il perd la structure spatiale, et comme l'icône n'est jamais exactement au même endroit, il ne peut pas apprendre grand-chose. Les convolutions sont indispensables ici.
- **B → C** : ajouter une 3e convolution et de la BatchNorm fait gagner environ 7 points, avec moins de paramètres. Sur les courbes, l'entraînement est aussi beaucoup plus rapide.
- **C → D** : remplacer la grosse couche dense par un Global Average Pooling divise le nombre de paramètres par 6 pour le même score. La plupart des paramètres de C étaient donc inutiles.
- **E · Mini-ResNet** est le meilleur sur tous les critères de précision, avec seulement 311k paramètres. Les connexions résiduelles permettent d'avoir un réseau plus profond qui converge vite : il dépasse 90 % en val dès la 5e epoch.
- Les écarts-types sont faibles (moins de 1 point en général), donc le classement entre architectures ne vient pas d'une seed chanceuse. Par contre l'écart entre C et D est plus petit que le bruit, on ne peut pas vraiment les départager.

**Choix final : le Mini-ResNet (E)**. Il est aussi bon que ResNet18 en étant 36 fois plus petit, 4 fois plus rapide à entraîner et 3 fois plus rapide en inférence.

## Transfer learning : est-ce que ça vaut le coup ?

J'ai testé ResNet18 pré-entraîné sur ImageNet de trois façons (les images sont agrandies en 64×64 avant d'entrer dans le réseau) :

- **F1 · gelé** : on n'entraîne que la dernière couche, les features ImageNet restent fixes ;
- **F2 · fine-tuné** : on entraîne tout, avec un learning rate 10 fois plus petit sur le backbone pour ne pas casser les poids pré-entraînés ;
- **F3 · from scratch** : même architecture mais sans les poids ImageNet. C'est le témoin, pour savoir si le gain vient du pré-entraînement ou juste de la taille du modèle.

![Transfer learning](bench_transfer.png)

Résultats :

- **Gelé (F1)** : seulement 67 %, bien moins bien qu'un petit CNN entraîné de zéro. Les features d'ImageNet (photos d'objets, d'animaux…) ne correspondent pas à des petites icônes de jeu de 32 px.
- **Fine-tuné (F2)** : il converge beaucoup plus vite (plus de 90 % en val dès la 1re epoch) et a la meilleure val (99,0 %). Mais en test il fait 96,4 %, autant que le from scratch (96,6 %) et que le Mini-ResNet (96,7 %).
- **From scratch (F3)** fait aussi bien que le fine-tuné. Le pré-entraînement n'apporte donc rien sur le score final.

**Conclusion : le transfer learning n'est pas intéressant ici.** Il fait seulement gagner quelques epochs au début, et on paie un modèle de 11M de paramètres beaucoup plus lent. Notre problème (26 classes, des images très différentes d'ImageNet et assez de données) se résout très bien avec un petit réseau entraîné de zéro.

## TensorBoard

```
tensorboard --logdir runs/bench
```

On y trouve :

- **Scalars** : loss et accuracy train/val de chaque run ;
- **HParams** : le tableau qui compare toutes les architectures et seeds (val acc, test acc, temps…) ;
- **Images** : la matrice de confusion sur le test pour chaque architecture (seed 0) ;
- **Projector** : les embeddings du test (avant la dernière couche) du MLP et du meilleur modèle (F2), pour comparer visuellement si les classes forment des groupes séparés.

Les figures `bench_archis.png`, `bench_transfer.png` et `bench_params.png` sont générées à partir des logs TensorBoard par `figures.py`, pour avoir la moyenne et l'écart-type sur les 3 seeds, ce que TensorBoard n'affiche pas directement.

## Limites

- Le val et le test sont petits (environ 450 images) et certaines classes n'ont que 2 à 4 images. Un point d'accuracy correspond à environ 5 images, donc les petits écarts entre les meilleurs modèles ne sont pas significatifs.
- Je ne regarde que l'accuracy. Avec des classes aussi déséquilibrées, un F1 macro ou le rappel par classe seraient plus justes pour les petites classes. La matrice de confusion dans TensorBoard permet quand même de les vérifier.
- Pour ResNet18 pré-entraîné, j'ai normalisé avec les statistiques de mon dataset et pas celles d'ImageNet. Ça pénalise peut-être un peu la version gelée, mais je ne pense pas que ça change la conclusion vu l'écart.

## Fichiers

| Fichier             | Rôle                                                      |
| ------------------- | --------------------------------------------------------- |
| `prepare_agents.py` | Découpe des icônes et split train/val/test                |
| `explore.py`        | Exploration du dataset et figures `explore_*.png`         |
| `mlp.py`, `cnn.py`  | Premiers modèles simples (MLP et CNN 2 conv)              |
| `bench.py`          | Benchmark de toutes les architectures + transfer learning |
| `figures.py`        | Figures du benchmark à partir des logs TensorBoard        |
| `bench_results.csv` | Résultats bruts de chaque run                             |
| `runs/`             | Logs TensorBoard                                          |

Installation et lancement :

```
pip install -r requirements.txt
python explore.py
python bench.py      # environ 25 min sur Mac M-series
```
