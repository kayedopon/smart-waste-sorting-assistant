import csv
import json
from pathlib import Path

import mlflow
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.dataset import CLASS_NAMES, create_loader

from src.select_threshold import (
    MODEL_PATH,
    DEVICE,
    load_model,
    collect_predictions,
    evaluate_threshold,
)


BATCH_SIZE = 16

SPLITS = ["test", "stress"]

RESULTS_DIR = Path("results/evaluation")
CONFIG_PATH = Path("results/selected_threshold.json")


def save_predictions(loader, confidences, predictions, labels,
                     threshold, output_dir):

    output_path = output_dir / "predictions.csv"

    with output_path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "true_class",
            "predicted_class",
            "confidence",
            "correct",
            "accepted",
            "final_decision",
        ])

        for sample, confidence, prediction, label in zip(
            loader.dataset.samples,
            confidences.tolist(),
            predictions.tolist(),
            labels.tolist(),
        ):

            image_path, expected_label = sample

            if expected_label != label:
                raise ValueError("Prediction and dataset order mismatch")

            accepted = confidence >= threshold

            writer.writerow([
                Path(image_path).as_posix(),
                CLASS_NAMES[label],
                CLASS_NAMES[prediction],
                confidence,
                prediction == label,
                accepted,
                CLASS_NAMES[prediction] if accepted else "Unsure",
            ])


def save_classification_report(labels, predictions, output_dir):

    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    output_path = output_dir / "classification_report.csv"

    with output_path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "class",
            "precision",
            "recall",
            "f1_score",
            "support",
        ])

        for class_name in CLASS_NAMES + ["macro avg", "weighted avg"]:

            metrics = report[class_name]

            writer.writerow([
                class_name,
                metrics["precision"],
                metrics["recall"],
                metrics["f1-score"],
                metrics["support"],
            ])

    print("\nClassification report:")

    print(classification_report(
        labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
    ))


def save_confusion_matrix(labels, predictions, split, output_dir):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
    )

    csv_path = output_dir / "confusion_matrix.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(["True / Predicted"] + CLASS_NAMES)

        for class_name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([class_name] + row.tolist())

    fig, ax = plt.subplots(figsize=(10, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
    )

    ax.set_title(f"Confusion Matrix - {split.capitalize()}")

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)

    # Identify the three most frequent misclassifications

    errors = []

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):

            if i != j and matrix[i, j] > 0:

                errors.append({
                    "true_class": CLASS_NAMES[i],
                    "predicted_class": CLASS_NAMES[j],
                    "count": int(matrix[i, j]),
                })

    errors.sort(
        key=lambda item: item["count"],
        reverse=True,
    )

    top_errors = errors[:3]

    print("\nMost frequent misclassifications:")

    for error in top_errors:

        print(
            f"{error['true_class']} -> "
            f"{error['predicted_class']}: "
            f"{error['count']}"
        )

    with (output_dir / "top_confusions.json").open("w") as file:
        json.dump(top_errors, file, indent=4)


def evaluate_split(model, split, threshold):

    output_dir = RESULTS_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)

    loader = create_loader(split, BATCH_SIZE)

    confidences, predictions, labels = collect_predictions(
        model, loader
    )

    accuracy = accuracy_score(labels, predictions)

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0,
    )

    correct_count = (predictions == labels).sum().item()

    selective_results = evaluate_threshold(
        threshold,
        confidences,
        predictions,
        labels,
    )

    results = {
        "split": split,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "correct_predictions": correct_count,
        "incorrect_predictions": len(labels) - correct_count,
        **selective_results,
    }

    print("\n" + "=" * 60)
    print(f"EVALUATION: {split.upper()}")
    print("=" * 60)

    print(f"Total images: {len(labels)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Correct predictions: {correct_count}")
    print(f"Incorrect predictions: {len(labels) - correct_count}")

    print("\nConfidence threshold results:")

    print(f"Threshold: {threshold:.2f}")
    print(f"Coverage: {results['coverage']:.2%}")

    selective_accuracy = results["selective_accuracy"]

    if selective_accuracy is not None:
        print(f"Selective accuracy: {selective_accuracy:.2%}")
    else:
        print("Selective accuracy: N/A")

    print(f"Accepted images: {results['accepted_images']}")
    print(f"Unsure images: {results['rejected_images']}")

    print(f"Correct accepted: {results['correct_accepted']}")

    print(
        f"Incorrect accepted: "
        f"{results['accepted_images'] - results['correct_accepted']}"
    )

    save_predictions(
        loader,
        confidences,
        predictions,
        labels,
        threshold,
        output_dir,
    )

    save_classification_report(
        labels,
        predictions,
        output_dir,
    )

    save_confusion_matrix(
        labels,
        predictions,
        split,
        output_dir,
    )

    with (output_dir / "metrics.json").open("w") as file:
        json.dump(results, file, indent=4)

    # Log numerical evaluation results to MLflow

    mlflow.log_metrics({
        f"{split}_{key}": value
        for key, value in results.items()
        if isinstance(value, (int, float))
    })

    mlflow.log_artifacts(
        str(output_dir),
        artifact_path=split,
    )

    return results


def main():

    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    threshold = config["threshold"]

    if Path(config["model_path"]) != MODEL_PATH:
        raise ValueError("Threshold configuration and model mismatch")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Smart Waste Sorting - Final Evaluation")

    model = load_model()

    with mlflow.start_run(run_name="final_model_evaluation"):

        mlflow.log_params({
            "model": "MobileNetV3-Small",
            "model_path": str(MODEL_PATH),
            "ablation": "augmentation",
            "seed": 42,
            "threshold": threshold,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
        })

        mlflow.set_tag(
            "dataset_type",
            "combined_photo_collection",
        )

        for split in SPLITS:
            evaluate_split(model, split, threshold)

    print("\nAll evaluation experiments completed.")


if __name__ == "__main__":
    main()