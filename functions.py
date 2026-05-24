import os

import torch
import torchvision
import torchvision.transforms as transforms


def get_dataloaders(dataset_name, batch_size=64):
    """Retourne les DataLoader pour le dataset choisi.

    Args:
        dataset_name (str): 'mnist' ou 'cifar'.
        batch_size (int): taille de batch pour l'entraînement et le test.

    Returns:
        tuple: (trainloader, testloader, in_channels)
    """

    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        trainset = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        testset = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=transform)
        in_channels = 1
    elif dataset_name == "cifar":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
        testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
        in_channels = 3
    else:
        raise ValueError("Dataset inconnu : choisir 'mnist' ou 'cifar'.")

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)
    return trainloader, testloader, in_channels


def print_device_info(device):
    """Affiche le device utilisé et les infos GPU si disponibles."""
    print(f"Utilisation de l'appareil : {device}")
    if torch.cuda.is_available():
        print(f"GPU détecté : {torch.cuda.get_device_name(0)}")
        print(f"Mémoire GPU totale : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("Aucun GPU détecté, utilisation du CPU")


def save_checkpoint(checkpoints_dir, epoch, model, optimizer, loss):
    """Sauvegarde l'état du modèle et de l'optimiseur dans un checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss
    }
    checkpoint_path = os.path.join(checkpoints_dir, f"checkpoint_epoch_{epoch}.pth")
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint sauvegardé : {checkpoint_path}")
    return checkpoint_path


def load_checkpoint(model, optimizer, checkpoint_path, device):
    """Charge un checkpoint et restaure les poids du modèle / état de l'optimiseur."""
    if checkpoint_path is None:
        raise ValueError("Aucun chemin de checkpoint fourni pour le chargement.")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Checkpoint invalide : attendu dict, obtenu {type(checkpoint).__name__}. "
            f"Chemin : {checkpoint_path}"
        )
    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint invalide : clé 'model_state_dict' absente. "
            f"Clés disponibles : {list(checkpoint.keys())}"
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"Checkpoint chargé : {checkpoint_path}")
    return checkpoint


def find_checkpoint_path(checkpoint_path, checkpoints_dir):
    """Résout le chemin du checkpoint en supportant les chemins relatifs au dossier checkpoints."""
    if checkpoint_path is None:
        return None

    if os.path.isabs(checkpoint_path):
        return checkpoint_path if os.path.exists(checkpoint_path) else None

    if os.path.exists(checkpoint_path):
        return os.path.abspath(checkpoint_path)

    candidate = os.path.join(checkpoints_dir, checkpoint_path)
    if os.path.exists(candidate):
        return os.path.abspath(candidate)

    if not checkpoint_path.endswith(".pth"):
        candidate_ext = candidate + ".pth"
        if os.path.exists(candidate_ext):
            return os.path.abspath(candidate_ext)

    return None


def get_latest_checkpoint(checkpoints_dir):
    """Retourne le chemin du dernier checkpoint disponible dans le dossier."""
    if not os.path.isdir(checkpoints_dir):
        return None
    files = [f for f in os.listdir(checkpoints_dir) if f.endswith(".pth")]
    if not files:
        return None
    files.sort()
    return os.path.abspath(os.path.join(checkpoints_dir, files[-1]))


def train(model, trainloader, criterion, optimizer, epochs, checkpoints_dir):
    """Effectue l'entraînement du modèle et sauvegarde un checkpoint par époque."""
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(model.device), labels.to(model.device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(trainloader)
        print(f"Époque {epoch}, perte moyenne: {avg_loss:.4f}")
        save_checkpoint(checkpoints_dir, epoch, model, optimizer, avg_loss)


def evaluate(model, testloader):
    """Évalue le modèle sur le jeu de test et affiche la précision."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(model.device), labels.to(model.device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total if total > 0 else 0.0
    print(f"Précision sur le test: {accuracy:.2f}%")
    return accuracy
