import json
import time
from pathlib import Path

import gradio as gr
import mlflow
import numpy as np
import onnxruntime as ort

from PIL import ImageOps
from torchvision import transforms

from src.dataset import CLASS_NAMES, MEAN, STD


MODEL_PATH = Path(
    "models/onnx/waste_sorting_fp32.onnx"
)

CONFIG_PATH = Path(
    "results/selected_threshold.json"
)

CPU_THREADS = 4

INPUT_NAME = "image"
OUTPUT_NAME = "logits"


# Same preprocessing as validation and testing

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def create_session():

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def softmax(logits):

    logits = logits - np.max(logits)

    probabilities = np.exp(logits)

    return probabilities / probabilities.sum()


def prepare_image(image):

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    tensor = preprocess(image)

    return tensor.unsqueeze(0).numpy()


def log_inference(
    probabilities,
    top_indices,
    decision,
    confidence,
    threshold,
    latency_ms,
):

    with mlflow.start_run(run_name="waste_prediction"):

        mlflow.log_params({
            "model": "MobileNetV3-Small",
            "model_path": str(MODEL_PATH),
            "model_format": "ONNX FP32",
            "device": "CPU",
            "threshold": threshold,
            "predicted_class": CLASS_NAMES[top_indices[0]],
            "final_decision": decision,
            "accepted": confidence >= threshold,
        })

        mlflow.log_metrics({
            "confidence": confidence,
            "inference_latency_ms": latency_ms,
        })

        # Record probabilities for all seven classes

        mlflow.log_metrics({
            f"probability_{class_name}": float(probability)
            for class_name, probability in zip(
                CLASS_NAMES,
                probabilities,
            )
        })

        # Record the three most probable classes

        for rank, index in enumerate(top_indices, start=1):

            mlflow.log_param(
                f"top_{rank}_class",
                CLASS_NAMES[index],
            )

            mlflow.log_metric(
                f"top_{rank}_confidence",
                float(probabilities[index]),
            )


def classify(image, session, threshold):

    if image is None:
        return "Please upload an image.", {}, ""

    input_array = prepare_image(image)

    # Measure model inference latency

    start = time.perf_counter()

    logits = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: input_array},
    )[0]

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    probabilities = softmax(logits.flatten())

    # Select the three most probable classes

    top_indices = np.argsort(probabilities)[::-1][:3]

    predicted_class = CLASS_NAMES[top_indices[0]]

    confidence = float(probabilities[top_indices[0]])

    top_predictions = {
        CLASS_NAMES[index]: float(probabilities[index])
        for index in top_indices
    }

    # Apply confidence threshold

    if confidence >= threshold:
        decision = predicted_class
    else:
        decision = "Unsure"

    log_inference(
        probabilities,
        top_indices,
        decision,
        confidence,
        threshold,
        latency_ms,
    )

    details = (
        f"Confidence: {confidence:.2%}\n"
        f"Threshold: {threshold:.2%}\n"
        f"Inference latency: {latency_ms:.2f} ms\n"
        f"Execution device: CPU\n"
        f"Model format: ONNX FP32"
    )

    print(
        f"Prediction: {predicted_class} | "
        f"Decision: {decision} | "
        f"Confidence: {confidence:.2%} | "
        f"Latency: {latency_ms:.2f} ms"
    )

    return decision, top_predictions, details


def main():

    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    threshold = config["threshold"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment(
        "Smart Waste Sorting - Inference"
    )

    session = create_session()

    # Warm up the inference engine

    dummy_input = np.zeros(
        (1, 3, 224, 224),
        dtype=np.float32,
    )

    for _ in range(10):

        session.run(
            [OUTPUT_NAME],
            {INPUT_NAME: dummy_input},
        )

    print(f"Model: {MODEL_PATH}")
    print("Device: CPU")
    print(f"Confidence threshold: {threshold}")

    def predict(image):

        return classify(
            image,
            session,
            threshold,
        )

    # Gradio interface

    with gr.Blocks(
        title="Smart Waste Sorting Assistant"
    ) as app:

        gr.Markdown(
            "# Smart Waste Sorting Assistant\n"
            "Upload a photograph to identify "
            "its waste category."
        )

        with gr.Row():

            with gr.Column():

                image_input = gr.Image(
                    type="pil",
                    label="Waste photograph",
                )

                classify_button = gr.Button(
                    "Classify waste",
                    variant="primary",
                )

                clear_button = gr.ClearButton(
                    value="Clear"
                )

            with gr.Column():

                decision_output = gr.Textbox(
                    label="Final decision",
                    interactive=False,
                )

                predictions_output = gr.Label(
                    label="Top 3 model predictions",
                    num_top_classes=3,
                )

                details_output = gr.Textbox(
                    label="Inference information",
                    lines=5,
                    interactive=False,
                )

        gr.Markdown(
            "### Supported categories\n"
            "Electronics, Glass, Metal, Organic waste, "
            "Paper, Plastic and Reject."
        )

        gr.Markdown(
            f"Predictions below {threshold:.0%} confidence "
            "are marked as **Unsure**."
        )

        gr.Markdown(
            "**Disclaimer:** This system is an educational "
            "prototype. Predictions may be incorrect. "
            "Always follow local waste-sorting regulations."
        )

        classify_button.click(
            fn=predict,
            inputs=image_input,
            outputs=[
                decision_output,
                predictions_output,
                details_output,
            ],
            concurrency_limit=1,
        )

        clear_button.add([
            image_input,
            decision_output,
            predictions_output,
            details_output,
        ])

    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()