import csv
import json
from pathlib import Path

import mlflow
import torch

from src.dataset import CLASS_NAMES, create_loader
from src.models import create_mobilenet


MODEL_PATH = Path("models/ablations/augmentation_seed_42.pth")

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 16

THRESHOLDS = [i / 100 for i in range(0, 100, 5)] + [0.99]

TARGET_ACCURACY = 0.90
MIN_COVERAGE = 0.50


def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Checkpoint class names do not match dataset")

    model = create_mobilenet()
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return model


def collect_predictions(model, loader):

    all_confidences = []
    all_predictions = []
    all_labels = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            confidences, predictions = probabilities.max(dim=1)

            all_confidences.extend(confidences.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    return (
        torch.tensor(all_confidences),
        torch.tensor(all_predictions),
        torch.tensor(all_labels),
    )


def evaluate_threshold(threshold, confidences, predictions, labels):

    accepted = confidences >= threshold

    total = len(labels)
    accepted_count = accepted.sum().item()

    correct_count = (
        (predictions == labels) & accepted
    ).sum().item()

    coverage = accepted_count / total

    accuracy = (
        correct_count / accepted_count
        if accepted_count > 0 else None
    )

    return {
        "threshold": threshold,
        "total_images": total,
        "accepted_images": accepted_count,
        "rejected_images": total - accepted_count,
        "correct_accepted": correct_count,
        "coverage": coverage,
        "selective_accuracy": accuracy,
    }


def select_threshold(results):

    eligible = [
        result for result in results
        if result["selective_accuracy"] is not None
        and result["coverage"] >= MIN_COVERAGE
    ]

    candidates = [
        result for result in eligible
        if result["selective_accuracy"] >= TARGET_ACCURACY
    ]

    if candidates:

        return max(
            candidates,
            key=lambda result: (
                result["coverage"],
                result["selective_accuracy"],
            ),
        )

    print("\nTarget accuracy was not achieved at minimum coverage.")
    print("Selecting the highest accuracy within the coverage limit.")

    return max(
        eligible,
        key=lambda result: (
            result["selective_accuracy"],
            result["coverage"],
        ),
    )


def main():

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Smart Waste Sorting - Confidence Threshold")

    model = load_model()
    val_loader = create_loader("validation", BATCH_SIZE)

    confidences, predictions, labels = collect_predictions(
        model, val_loader
    )

    results = []

    with mlflow.start_run(run_name="threshold_selection"):

        mlflow.log_params({
            "model_path": str(MODEL_PATH),
            "split": "validation",
            "validation_images": len(labels),
            "target_accuracy": TARGET_ACCURACY,
            "minimum_coverage": MIN_COVERAGE,
            "device": str(DEVICE),
        })

        print(
            f"{'Threshold':>10} | "
            f"{'Coverage':>10} | "
            f"{'Accuracy':>10} | "
            f"{'Accepted':>10} | "
            f"{'Rejected':>10}"
        )

        print("-" * 65)

        for step, threshold in enumerate(THRESHOLDS):

            result = evaluate_threshold(
                threshold,
                confidences,
                predictions,
                labels,
            )

            results.append(result)

            accuracy = result["selective_accuracy"]

            accuracy_text = (
                f"{accuracy:.2%}"
                if accuracy is not None else "N/A"
            )

            print(
                f"{threshold:10.2f} | "
                f"{result['coverage']:10.2%} | "
                f"{accuracy_text:>10} | "
                f"{result['accepted_images']:10d} | "
                f"{result['rejected_images']:10d}"
            )

            metrics = {
                "threshold": threshold,
                "coverage": result["coverage"],
                "accepted_images": result["accepted_images"],
                "rejected_images": result["rejected_images"],
            }

            if accuracy is not None:
                metrics["selective_accuracy"] = accuracy

            mlflow.log_metrics(metrics, step=step)

        selected = select_threshold(results)

        target_met = (
            selected["selective_accuracy"] >= TARGET_ACCURACY
        )

        csv_path = RESULTS_DIR / "confidence_thresholds.csv"

        with csv_path.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys(),
            )

            writer.writeheader()
            writer.writerows(results)

        config_path = RESULTS_DIR / "selected_threshold.json"

        with config_path.open("w") as file:

            json.dump({
                "model_path": str(MODEL_PATH),
                "split": "validation",
                "target_accuracy": TARGET_ACCURACY,
                "minimum_coverage": MIN_COVERAGE,
                "target_met": target_met,
                **selected,
            }, file, indent=4)

        mlflow.log_metrics({
            "selected_threshold": selected["threshold"],
            "selected_coverage": selected["coverage"],
            "selected_accuracy": selected["selective_accuracy"],
        })

        mlflow.log_param("target_met", target_met)

        mlflow.log_artifact(str(csv_path))
        mlflow.log_artifact(str(config_path))

        print("\nSelected confidence threshold")
        print("-" * 40)

        print(f"Threshold: {selected['threshold']:.2f}")
        print(f"Coverage: {selected['coverage']:.2%}")
        print(f"Accuracy: {selected['selective_accuracy']:.2%}")
        print(f"Accepted images: {selected['accepted_images']}")
        print(f"Rejected images: {selected['rejected_images']}")
        print(f"Target achieved: {target_met}")


if __name__ == "__main__":
    main()