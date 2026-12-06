import csv
import json
import random
from pathlib import Path

import mlflow
import torch
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.dataset import CLASS_NAMES, MEAN, STD, create_loader
from src.select_threshold import MODEL_PATH, DEVICE, load_model


SEED = 42

CORRECT_SAMPLES = 10
INCORRECT_SAMPLES = 10

EVALUATION_DIR = Path("results/evaluation")
RESULTS_DIR = Path("results/gradcam")
CONFIG_PATH = Path("results/selected_threshold.json")


def generate_gradcam(model, image):

    activations = {}

    def forward_hook(module, inputs, output):
        activations["features"] = output

    target_layer = model.features[-1]

    handle = target_layer.register_forward_hook(forward_hook)

    try:

        image = image.unsqueeze(0).to(DEVICE)
        image.requires_grad_(True)

        with torch.enable_grad():

            logits = model(image)

            probabilities = torch.softmax(logits, dim=1)

            confidence, prediction = probabilities.max(dim=1)

            features = activations["features"]

            gradients = torch.autograd.grad(
                logits[0, prediction.item()],
                features,
            )[0]

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True,
            )

            heatmap = (weights * features).sum(dim=1)

            heatmap = F.relu(heatmap)

            heatmap = F.interpolate(
                heatmap.unsqueeze(1),
                size=image.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            heatmap = heatmap.squeeze()

            heatmap = heatmap / (heatmap.max() + 1e-8)

        return (
            heatmap.detach().cpu().numpy(),
            prediction.item(),
            confidence.item(),
        )

    finally:
        handle.remove()


def denormalize(image):

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    image = image.cpu() * std + mean

    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def save_visualization(
    image,
    heatmap,
    true_class,
    predicted_class,
    confidence,
    threshold,
    output_path,
):

    original = denormalize(image)

    correct = true_class == predicted_class

    decision = (
        predicted_class
        if confidence >= threshold
        else "Unsure"
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(original)
    axes[0].set_title("Model input")

    axes[1].imshow(
        heatmap,
        cmap="jet",
        vmin=0,
        vmax=1,
    )

    axes[1].set_title("Grad-CAM heatmap")

    axes[2].imshow(original)

    axes[2].imshow(
        heatmap,
        cmap="jet",
        vmin=0,
        vmax=1,
        alpha=0.45 * heatmap,
    )

    axes[2].set_title("Grad-CAM overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"True: {true_class} | "
        f"Predicted: {predicted_class} | "
        f"Confidence: {confidence:.2%}\n"
        f"Correct: {correct} | Decision: {decision}",
        color="green" if correct else "red",
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


def load_predictions(split):

    path = EVALUATION_DIR / split / "predictions.csv"

    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def analyze_test(model, threshold):

    loader = create_loader("test")
    dataset = loader.dataset

    sample_indices = {
        Path(path).resolve(): index
        for index, (path, label) in enumerate(dataset.samples)
    }

    predictions = load_predictions("test")

    correct = [
        row for row in predictions
        if row["correct"].lower() == "true"
    ]

    incorrect = [
        row for row in predictions
        if row["correct"].lower() == "false"
    ]

    rng = random.Random(SEED)

    selected_correct = rng.sample(
        correct,
        CORRECT_SAMPLES,
    )

    selected_incorrect = rng.sample(
        incorrect,
        INCORRECT_SAMPLES,
    )

    selected = selected_correct + selected_incorrect

    correct_dir = RESULTS_DIR / "test" / "correct"
    incorrect_dir = RESULTS_DIR / "test" / "incorrect"

    correct_dir.mkdir(parents=True, exist_ok=True)
    incorrect_dir.mkdir(parents=True, exist_ok=True)

    counters = {
        "correct": 0,
        "incorrect": 0,
    }

    visualization_rows = []

    for number, row in enumerate(selected, start=1):

        image_path = Path(row["image_path"])

        index = sample_indices[image_path.resolve()]

        image, label = dataset[index]

        heatmap, prediction, confidence = generate_gradcam(
            model,
            image,
        )

        true_class = CLASS_NAMES[label]
        predicted_class = CLASS_NAMES[prediction]

        if (
            true_class != row["true_class"]
            or predicted_class != row["predicted_class"]
        ):
            raise ValueError(
                f"Evaluation prediction mismatch: {image_path}"
            )

        is_correct = label == prediction

        category = "correct" if is_correct else "incorrect"

        counters[category] += 1

        output_dir = RESULTS_DIR / "test" / category

        output_path = output_dir / (
            f"{counters[category]:02d}_{image_path.stem}.png"
        )

        save_visualization(
            image,
            heatmap,
            true_class,
            predicted_class,
            confidence,
            threshold,
            output_path,
        )

        visualization_rows.append({
            "image_path": str(image_path),
            "true_class": true_class,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "correct": is_correct,
            "accepted": confidence >= threshold,
            "gradcam_path": str(output_path),
        })

        print(
            f"{number:02d}/{len(selected)} | "
            f"{category.upper()} | "
            f"{true_class} -> {predicted_class} | "
            f"Confidence: {confidence:.2%}"
        )

    return visualization_rows, counters


def save_visualization_records(rows):

    output_path = RESULTS_DIR / "visualizations.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_error_analysis(visualizations):

    output_path = RESULTS_DIR / "error_analysis.csv"

    gradcam_paths = {
        Path(row["image_path"]).resolve(): row["gradcam_path"]
        for row in visualizations
        if not row["correct"]
    }

    existing = {}

    if output_path.exists():

        with output_path.open("r", encoding="utf-8") as file:

            for row in csv.DictReader(file):

                key = (row["split"], row["image_path"])
                existing[key] = row

    errors = []

    for split in ["test", "stress"]:

        predictions = load_predictions(split)

        for row in predictions:

            if row["correct"].lower() != "false":
                continue

            image_path = row["image_path"]

            previous = existing.get(
                (split, image_path),
                {},
            )

            errors.append({
                "split": split,
                "image_path": image_path,
                "true_class": row["true_class"],
                "predicted_class": row["predicted_class"],
                "confidence": row["confidence"],
                "accepted": row["accepted"],
                "gradcam_path": (
                    gradcam_paths.get(
                        Path(image_path).resolve(), ""
                    )
                    if split == "test" else ""
                ),
                "error_category": previous.get(
                    "error_category", ""
                ),
                "notes": previous.get("notes", ""),
            })

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "image_path",
                "true_class",
                "predicted_class",
                "confidence",
                "accepted",
                "gradcam_path",
                "error_category",
                "notes",
            ],
        )

        writer.writeheader()
        writer.writerows(errors)

    return len(errors)


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    if Path(config["model_path"]) != MODEL_PATH:
        raise ValueError("Threshold configuration and model mismatch")

    threshold = config["threshold"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Smart Waste Sorting - Grad-CAM")

    model = load_model()

    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_PATH}")
    print(f"Confidence threshold: {threshold}")

    with mlflow.start_run(run_name="gradcam_analysis"):

        mlflow.log_params({
            "model_path": str(MODEL_PATH),
            "target_layer": "features[-1]",
            "target_class": "predicted_class",
            "threshold": threshold,
            "seed": SEED,
            "split": "test",
            "device": str(DEVICE),
            "correct_samples": CORRECT_SAMPLES,
            "incorrect_samples": INCORRECT_SAMPLES,
        })

        visualizations, counters = analyze_test(
            model,
            threshold,
        )

        save_visualization_records(visualizations)

        total_errors = save_error_analysis(visualizations)

        mlflow.log_metrics({
            "correct_visualizations": counters["correct"],
            "incorrect_visualizations": counters["incorrect"],
            "total_visualizations": len(visualizations),
            "total_classification_errors": total_errors,
        })

        mlflow.log_artifacts(
            str(RESULTS_DIR),
            artifact_path="gradcam",
        )

    print("\nGrad-CAM analysis completed.")
    print(f"Correct visualizations: {counters['correct']}")
    print(f"Incorrect visualizations: {counters['incorrect']}")
    print(f"Total visualizations: {len(visualizations)}")
    print(f"Errors awaiting categorization: {total_errors}")


if __name__ == "__main__":
    main()