
import time
import statistics
from pathlib import Path

import mlflow
import torch
from torch import nn, optim
from torchvision import transforms

from src.dataset import CLASS_NAMES, create_loader, MEAN, STD
from src.models import create_mobilenet, configure_mobilenet
from src.train_transfer import set_seed, train_epoch, validate, DEVICE


SEEDS = [42, 123, 2026]

ABLATIONS = [
    "augmentation",
    "dropout",
    "class_weighting",
]

EPOCHS = 15
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

MODEL_DIR = Path("models/ablations")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def stronger_augmentation():

    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.15,
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

def run_ablation(ablation, seed):

    set_seed(seed)

    # Load the same frozen checkpoint used in fine-tuning
    frozen_checkpoint = Path(
        f"models/mobilenet_frozen_seed_{seed}.pth"
    )

    if not frozen_checkpoint.is_file():
        raise FileNotFoundError(frozen_checkpoint)

    train_loader = create_loader("train", BATCH_SIZE)
    val_loader = create_loader("validation", BATCH_SIZE)

    model = create_mobilenet()

    checkpoint = torch.load(
        frozen_checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = configure_mobilenet(model, "fine_tune").to(DEVICE)

    # Apply exactly one ablation

    if ablation == "augmentation":
        train_loader.dataset.transform = stronger_augmentation()

    if ablation == "dropout":
        model.classifier[2].p = 0.5

    # Loss function and optimizer

    criterion = nn.CrossEntropyLoss()
    val_criterion = nn.CrossEntropyLoss()

    if ablation == "class_weighting":

        labels = [
            label for _, label in train_loader.dataset.samples
        ]

        counts = torch.bincount(
            torch.tensor(labels),
            minlength=len(CLASS_NAMES),
        ).float()

        if torch.any(counts == 0):
            raise ValueError("A training class has no samples")

        weights = counts.sum() / (len(CLASS_NAMES) * counts)

        criterion = nn.CrossEntropyLoss(
            weight=weights.to(DEVICE)
        )

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
    )

    # MLflow experiment

    checkpoint_path = MODEL_DIR / f"{ablation}_seed_{seed}.pth"

    best_f1 = -1
    best_accuracy = 0
    best_epoch = 0

    with mlflow.start_run(run_name=f"{ablation}_seed_{seed}"):

        mlflow.log_params({
            "model": "MobileNetV3-Small",
            "ablation": ablation,
            "seed": seed,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "precision": "FP32",
            "device": str(DEVICE),
            "unfrozen_feature_blocks": 3,
            "augmentation": (
                "strong" if ablation == "augmentation" else "default"
            ),
            "dropout": 0.5 if ablation == "dropout" else 0.2,
            "class_weighting": ablation == "class_weighting",
            "initial_checkpoint": str(frozen_checkpoint),
        })

        mlflow.set_tag("dataset_type", "combined_photo_collection")

        hypotheses = {
            "augmentation": "Stronger augmentation improves generalization",
            "dropout": "Higher dropout reduces overfitting",
            "class_weighting": "Class weighting improves minority-class recognition",
        }

        mlflow.set_tag("hypothesis", hypotheses[ablation])

        start_time = time.perf_counter()

        # Training loop

        for epoch in range(1, EPOCHS + 1):

            train_loss, train_acc = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                "fine_tune",
            )

            val_loss, val_acc, val_f1 = validate(
                model,
                val_loader,
                val_criterion,
            )

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
            }, step=epoch)

            print(
                f"{ablation} | Seed {seed} | "
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

            # Save the best model
            if val_f1 > best_f1:

                best_f1 = val_f1
                best_accuracy = val_acc
                best_epoch = epoch

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "model": "MobileNetV3-Small",
                    "ablation": ablation,
                    "seed": seed,
                    "epoch": epoch,
                    "class_names": checkpoint["class_names"],
                    "val_macro_f1": val_f1,
                    "val_accuracy": val_acc,
                }, checkpoint_path)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        training_time = time.perf_counter() - start_time

        mlflow.log_metrics({
            "best_val_macro_f1": best_f1,
            "best_val_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "training_seconds": training_time,
        })

        mlflow.log_artifact(
            str(checkpoint_path),
            artifact_path="checkpoints",
        )

        print(f"\n{ablation} | Seed {seed} completed")
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation macro-F1: {best_f1:.4f}")
        print(f"Training time: {training_time:.1f} seconds\n")

    return best_f1

if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Smart Waste Sorting - Ablations")

    print(f"Training device: {DEVICE}")

    for ablation in ABLATIONS:

        results = []

        for seed in SEEDS:
            best_f1 = run_ablation(ablation, seed)
            results.append(best_f1)

        print("=" * 50)
        print(f"ABLATION: {ablation}")
        print(f"Mean macro-F1: {statistics.mean(results):.4f}")

        if len(results) > 1:
            print(
                f"Standard deviation: "
                f"{statistics.stdev(results):.4f}"
            )

        print("=" * 50)

    print("All ablation experiments completed.")
