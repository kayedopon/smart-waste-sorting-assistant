import csv
import json
import random
import time
import statistics
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import torch
import onnx
import onnxruntime as ort

from sklearn.metrics import accuracy_score, f1_score

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from onnxruntime.quantization.shape_inference import (
    quant_pre_process,
)

from src.dataset import CLASS_NAMES, create_loader
from src.models import create_mobilenet


MODEL_PATH = Path(
    "models/ablations/augmentation_seed_42.pth"
)

EXPORT_DIR = Path("models/onnx")
RESULTS_DIR = Path("results/onnx")

FP32_PATH = EXPORT_DIR / "waste_sorting_fp32.onnx"
INT8_PATH = EXPORT_DIR / "waste_sorting_int8.onnx"

CONFIG_PATH = Path("results/selected_threshold.json")

SEED = 42

IMAGE_SIZE = 224
CPU_THREADS = 4

CALIBRATION_PER_CLASS = 15
WARMUP_RUNS = 10

INPUT_NAME = "image"
OUTPUT_NAME = "logits"


def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Class names do not match")

    model = create_mobilenet()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.cpu()
    model.eval()

    return model


def export_model(model):

    dummy_input = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE
    )

    with tempfile.TemporaryDirectory() as temp_dir:

        raw_path = Path(temp_dir) / "raw_model.onnx"

        torch.onnx.export(
            model,
            dummy_input,
            str(raw_path),
            export_params=True,
            opset_version=17,
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            do_constant_folding=True,
            dynamo=False,
        )

        quant_pre_process(
            str(raw_path),
            str(FP32_PATH),
            skip_symbolic_shape=True,
        )

    onnx.checker.check_model(str(FP32_PATH))

    print(f"FP32 model exported: {FP32_PATH}")


def create_session(model_path):

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def verify_export(model):

    generator = torch.Generator().manual_seed(SEED)

    image = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE,
        generator=generator,
    )

    with torch.inference_mode():

        pytorch_output = model(image).numpy()

    session = create_session(FP32_PATH)

    onnx_output = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: image.numpy()},
    )[0]

    np.testing.assert_allclose(
        pytorch_output,
        onnx_output,
        rtol=1e-3,
        atol=1e-4,
    )

    max_difference = float(
        np.abs(pytorch_output - onnx_output).max()
    )

    print("ONNX export verification passed")

    print(
        f"Maximum logit difference: "
        f"{max_difference:.8f}"
    )

    return max_difference


class WasteCalibrationReader(CalibrationDataReader):

    def __init__(self):

        train_dataset = create_loader(
            "train"
        ).dataset

        val_dataset = create_loader(
            "validation"
        ).dataset

        # Use inference preprocessing instead of
        # random training augmentation
        train_dataset.transform = val_dataset.transform

        rng = random.Random(SEED)

        indices = []

        for class_index in range(len(CLASS_NAMES)):

            class_indices = [
                index
                for index, (_, label)
                in enumerate(train_dataset.samples)
                if label == class_index
            ]

            if len(class_indices) < CALIBRATION_PER_CLASS:
                raise ValueError(
                    "Insufficient calibration images"
                )

            indices.extend(
                rng.sample(
                    class_indices,
                    CALIBRATION_PER_CLASS,
                )
            )

        self.samples = []

        for index in indices:

            image, _ = train_dataset[index]

            self.samples.append({
                INPUT_NAME: image.unsqueeze(0).numpy()
            })

        self.rewind()

    def get_next(self):

        return next(self.iterator, None)

    def rewind(self):

        self.iterator = iter(self.samples)


def quantize_model():

    calibration_reader = WasteCalibrationReader()

    print(
        f"Calibration images: "
        f"{len(calibration_reader.samples)}"
    )

    quantize_static(
        model_input=str(FP32_PATH),
        model_output=str(INT8_PATH),
        calibration_data_reader=calibration_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=[
            "Conv",
            "Gemm",
            "MatMul",
        ],
    )

    onnx.checker.check_model(str(INT8_PATH))

    print(f"INT8 model exported: {INT8_PATH}")

    return len(calibration_reader.samples)


def prepare_samples(split):

    dataset = create_loader(split).dataset

    samples = []

    for index in range(len(dataset)):

        image, label = dataset[index]

        tensor = image.unsqueeze(0).contiguous()

        samples.append((
            tensor,
            tensor.numpy(),
            label,
        ))

    return samples


def softmax(logits):

    logits = logits - np.max(logits)

    probabilities = np.exp(logits)

    return probabilities / probabilities.sum()


def benchmark(name, model_path, predict, samples,
              split, threshold):

    latencies = []
    predictions = []
    labels = []
    confidences = []

    # Warm up the inference engine
    for index in range(WARMUP_RUNS):

        tensor, array, _ = samples[
            index % len(samples)
        ]

        predict(tensor, array)

    # Measure batch-size-one inference
    for tensor, array, label in samples:

        start = time.perf_counter()

        logits = predict(tensor, array)

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        probabilities = softmax(logits.flatten())

        prediction = int(probabilities.argmax())
        confidence = float(probabilities.max())

        latencies.append(latency_ms)

        predictions.append(prediction)
        labels.append(label)
        confidences.append(confidence)

    predictions = np.array(predictions)
    labels = np.array(labels)
    confidences = np.array(confidences)

    accepted = confidences >= threshold

    accepted_count = int(accepted.sum())

    correct_accepted = int(
        ((predictions == labels) & accepted).sum()
    )

    results = {
        "model": name,
        "split": split,
        "images": len(samples),
        "size_mb": model_path.stat().st_size / (1024 ** 2),
        "median_latency_ms": statistics.median(latencies),
        "mean_latency_ms": statistics.mean(latencies),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=list(range(len(CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        ),
        "coverage": float(accepted.mean()),
        "selective_accuracy": (
            correct_accepted / accepted_count
            if accepted_count > 0 else None
        ),
    }

    return results


def save_results(results):

    output_path = RESULTS_DIR / "comparison.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    return output_path


def print_results(results):

    print("\n" + "=" * 90)

    print(
        f"{'Model':<18} | "
        f"{'Size MB':>8} | "
        f"{'Median ms':>10} | "
        f"{'Accuracy':>10} | "
        f"{'Macro-F1':>10}"
    )

    print("-" * 90)

    for result in results:

        print(
            f"{result['model']:<18} | "
            f"{result['size_mb']:8.2f} | "
            f"{result['median_latency_ms']:10.2f} | "
            f"{result['accuracy']:10.4f} | "
            f"{result['macro_f1']:10.4f}"
        )


def main():

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(CPU_THREADS)

    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    if Path(config["model_path"]) != MODEL_PATH:
        raise ValueError("Model configuration mismatch")

    threshold = config["threshold"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment(
        "Smart Waste Sorting - ONNX and Quantization"
    )

    model = load_model()

    with mlflow.start_run(
        run_name="onnx_export_and_quantization"
    ):

        mlflow.log_params({
            "model_path": str(MODEL_PATH),
            "device": "cpu",
            "cpu_threads": CPU_THREADS,
            "batch_size": 1,
            "opset_version": 17,
            "quantization": "static_int8",
            "quantization_format": "QDQ",
            "calibration_split": "train",
            "calibration_per_class": CALIBRATION_PER_CLASS,
            "threshold": threshold,
            "warmup_runs": WARMUP_RUNS,
        })

        export_model(model)

        max_difference = verify_export(model)

        calibration_count = quantize_model()

        mlflow.log_metrics({
            "export_max_logit_difference": max_difference,
            "calibration_images": calibration_count,
        })

        fp32_session = create_session(FP32_PATH)
        int8_session = create_session(INT8_PATH)

        def predict_pytorch(tensor, array):

            with torch.inference_mode():

                return model(tensor).numpy()

        def predict_fp32(tensor, array):

            return fp32_session.run(
                [OUTPUT_NAME],
                {INPUT_NAME: array},
            )[0]

        def predict_int8(tensor, array):

            return int8_session.run(
                [OUTPUT_NAME],
                {INPUT_NAME: array},
            )[0]

        variants = [
            ("PyTorch FP32", MODEL_PATH, predict_pytorch),
            ("ONNX FP32", FP32_PATH, predict_fp32),
            ("ONNX INT8", INT8_PATH, predict_int8),
        ]

        all_results = []

        for split in ["validation", "test", "stress"]:

            samples = prepare_samples(split)

            split_results = []

            print(f"\nBenchmarking split: {split}")

            for name, path, predictor in variants:

                result = benchmark(
                    name,
                    path,
                    predictor,
                    samples,
                    split,
                    threshold,
                )

                split_results.append(result)
                all_results.append(result)

                prefix = (
                    f"{split}_"
                    f"{name.lower().replace(' ', '_')}"
                )

                mlflow.log_metrics({
                    f"{prefix}_{key}": value
                    for key, value in result.items()
                    if isinstance(value, (int, float))
                })

            print_results(split_results)

        output_path = save_results(all_results)

        mlflow.log_artifact(str(output_path))

        mlflow.log_artifact(
            str(FP32_PATH),
            artifact_path="models",
        )

        mlflow.log_artifact(
            str(INT8_PATH),
            artifact_path="models",
        )

    print("\nONNX export and quantization completed.")


if __name__ == "__main__":
    main()