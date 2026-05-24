# ImageClassificationMNIST&CIFAR-10

Ce projet contient un script PyTorch pour entraîner et évaluer un modèle de classification d'images sur **MNIST** ou **CIFAR-10**.

## Fonctionnalités

- Entraînement d'un CNN simple sur `mnist` ou `cifar`
- Évaluation sur le jeu de test correspondant
- Sauvegarde automatique des checkpoints dans `checkpoints/`
- Chargement d'un checkpoint existant pour relancer un test
- Choix du mode via la ligne de commande

## Structure du projet

- `main.py` : point d'entrée, configure les arguments CLI et orchestre l'entraînement/test
- `functions.py` : contient les fonctions utilitaires et les helpers d'entraînement, de test et de checkpoint
- `data/` : datasets téléchargés automatiquement par torchvision
- `checkpoints/` : checkpoints sauvegardés durant l'entraînement
- `.gitignore` : ignore les données et les checkpoints

## Prérequis

- Python 3.x
- PyTorch
- torchvision

Vous pouvez installer les dépendances avec :

```bash
pip install torch torchvision
```

## Utilisation

### 1. Entraîner uniquement

```bash
python main.py --mode train --dataset cifar --epochs 20 --batch-size 64
```

### 2. Tester uniquement

```bash
python main.py --mode test --dataset cifar --checkpoint checkpoints/checkpoint_epoch_20.pth
```

Si vous ne fournissez pas de checkpoint en mode `test`, le script essaie d'utiliser automatiquement le dernier checkpoint disponible.

### 3. Entraîner puis tester

```bash
python main.py --mode both --dataset cifar --epochs 20 --batch-size 64
```

## Options disponibles

- `--mode` : `train`, `test` ou `both`
- `--dataset` : `mnist` ou `cifar`
- `--epochs` : nombre d'époques d'entraînement
- `--batch-size` : taille des batches
- `--checkpoint` : chemin du checkpoint à charger pour le test

## Format des checkpoints

Chaque checkpoint est sauvegardé dans `checkpoints/` sous la forme :

```text
checkpoint_epoch_<n>.pth
```

Il contient :

- `epoch`
- `model_state_dict`
- `optimizer_state_dict`
- `loss`

## Remarques

- Le dossier `data/` est automatiquement géré par `torchvision`.
- Le dossier `checkpoints/` est créé automatiquement si besoin.
- Le script utilise un CNN simple, adapté aux dimensions de `mnist` et `cifar`.
- Les helpers de chargement de données, de sauvegarde/chargement des checkpoints et d'entraînement/évaluation sont regroupés dans `functions.py`.

## Exemple rapide

```bash
python main.py --mode both --dataset mnist --epochs 2 --batch-size 64
```

Ce lancement entraînera le modèle sur MNIST puis affichera la précision sur le jeu de test.
