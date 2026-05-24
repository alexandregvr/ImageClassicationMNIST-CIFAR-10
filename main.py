# Script de classification d'images avec PyTorch.
# Permet d'entraîner, de tester ou de faire les deux sur MNIST ou CIFAR-10.
import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim

from functions import (
    evaluate,
    find_checkpoint_path,
    get_dataloaders,
    get_latest_checkpoint,
    load_checkpoint,
    print_device_info,
    train,
)


class SimpleCNN(nn.Module):
    """Petit CNN simple pour la classification d'images.

    Architecture :
      conv -> relu -> pool -> conv -> relu -> pool -> fc -> relu -> fc
    """

    def __init__(self, in_channels=3, num_classes=10):
        super(SimpleCNN, self).__init__()
        # Première convolution : entrée channels (1 ou 3) -> 32 filtres
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Deuxième convolution : 32 filtres -> 64 filtres
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        # Calcul de la taille d'entrée de la couche fully connected selon le dataset
        fc_input_size = 64 * 8 * 8 if in_channels == 3 else 64 * 7 * 7
        self.fc1 = nn.Linear(fc_input_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Propagation avant du réseau."""
        # Convolution + activation + pool
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        # Aplatir pour les couches fully connected
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def main():
    """Point d'entrée : parse les arguments et exécute le mode choisi."""

    parser = argparse.ArgumentParser(description="Programme d'entraînement et de test PyTorch")
    parser.add_argument("--mode", choices=["train", "test", "both"], default="both",
                        help="Mode d'exécution : train, test ou both")
    parser.add_argument("--dataset", choices=["cifar", "mnist"], default="cifar",
                        help="Dataset à utiliser")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Nombre d'époques pour l'entraînement")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Taille de batch pour l'entraînement et le test")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Chemin du checkpoint à charger avant le test")
    args = parser.parse_args()

    # Récupération des données et configuration du modèle.
    # Le device peut être GPU si CUDA est disponible, sinon CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_device_info(device)

    # Chargement des DataLoader pour l'entraînement et le test.
    trainloader, testloader, in_channels = get_dataloaders(args.dataset, args.batch_size)

    # Création du modèle adapté au dataset choisi.
    model = SimpleCNN(in_channels=in_channels).to(device)
    model.device = device

    # Critère de perte et optimiseur pour la descente de gradient.
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Dossier des checkpoints, relatif au script principal.
    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoints_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    if args.mode in ["train", "both"]:
        # Entraînement si demandé ou si les deux modes sont sélectionnés.
        train(model, trainloader, criterion, optimizer, args.epochs, checkpoints_dir)

    if args.mode in ["test", "both"]:
        # Résout le chemin de checkpoint demandé.
        checkpoint_path = find_checkpoint_path(args.checkpoint, checkpoints_dir)

        if checkpoint_path is None:
            if args.mode == "test":
                # Si aucun checkpoint explicite et mode test pur, cherche le dernier checkpoint existant.
                checkpoint_path = get_latest_checkpoint(checkpoints_dir)
                if checkpoint_path is not None:
                    print(f"Aucun checkpoint explicite fourni. Utilisation du dernier checkpoint : {checkpoint_path}")
            else:
                checkpoint_path = get_latest_checkpoint(checkpoints_dir)
                if checkpoint_path is not None:
                    print(f"Utilisation du dernier checkpoint disponible : {checkpoint_path}")

        if checkpoint_path is not None:
            load_checkpoint(model, optimizer, checkpoint_path, device)
        elif args.mode == "test":
            print("Aucun checkpoint trouvé dans le dossier checkpoints. Vérifie le nom ou le dossier.")
            available = [f for f in os.listdir(checkpoints_dir) if f.endswith('.pth')]
            if available:
                print("Checkpoints disponibles :")
                for f in available:
                    print(f"  - {f}")
        else:
            print("Aucun checkpoint trouvé. Le test s'exécutera avec un modèle non entraîné.")

        evaluate(model, testloader)


if __name__ == "__main__":
    main()


