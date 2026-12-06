# Smart Waste-Sorting Assistant

Deep Learning (FMISB21502) · Vilnius Tech

An educational image-classification application that identifies waste from a photograph. The system uses a fine-tuned MobileNetV3-Small model exported to ONNX and runs locally on a CPU through Gradio. It displays the three most likely classes and returns **Unsure** when the highest predicted probability is below 0.80.

## 1. Supported classes

Electronics, Glass, Metal, Organic waste (`Organic_waste`), Paper, Plastic and Reject. The Reject class represents other or unsuitable items; Unsure is a separate confidence-based decision, not a learned class. See [MODEL_CARD.md](MODEL_CARD.md) for definitions, limitations and evaluation details.

## 2. Repository layout

```text
.
├── data/
│   ├── Electronics/
│   ├── Glass/
│   ├── Metal/
│   ├── Organic_waste/
│   ├── Paper/
│   ├── Plastic/
│   ├── Reject/
│   ├── Stress/                 # Same seven class folders
│   └── metadata.csv            # Image paths, labels, splits and collection metadata
├── src/
│   ├── dataset.py
│   ├── split_dataset.py
│   ├── models.py
│   ├── train.py
│   ├── train_transfer.py
│   ├── train_ablations.py
│   ├── select_threshold.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── export_onnx.py
│   └── app.py
├── models/
│   ├── ablations/
│   └── onnx/
│       ├── waste_sorting_fp32.onnx
│       └── waste_sorting_int8.onnx
├── results/
│   ├── confidence_thresholds.csv
│   ├── selected_threshold.json
│   ├── evaluation/
│   ├── gradcam/
│   └── onnx/comparison.csv
├── mlflow.db                  # Created by MLflow
├── README.md
└── MODEL_CARD.md
```

Run all commands from the repository root. Generated artifacts appear after their corresponding scripts run. The data and trained models must be present in the checkout or supplied separately in the locations above.

## 3. Environment setup

The project was developed on Windows using a Python virtual environment. Training used CUDA and FP32; application inference uses CPU only. The exact Python and dependency versions should be captured from the working environment before submission:

```powershell
python --version
python -m pip freeze > requirements.txt
```

On a fresh Windows checkout, create and activate a virtual environment using the same Python version as the original environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the dependency lock file has not yet been generated, the main dependencies can be installed with the following commands (these install compatible available versions rather than reproducing exact original versions):

```powershell
python -m pip install torch torchvision
python -m pip install numpy pillow scikit-learn matplotlib mlflow onnx onnxruntime gradio
```

For GPU training, use a CUDA-enabled PyTorch/TorchVision build compatible with the installed NVIDIA driver. See https://pytorch.org/get-started/locally/ for the appropriate installation command. CPU execution is sufficient for the deployed app. Check the environment with:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## 4. Run the application

If `models/onnx/waste_sorting_fp32.onnx` and `results/selected_threshold.json` are already available, no training or export is needed.

```powershell
python -m src.app
```

Open http://127.0.0.1:7860, upload an image and click **Classify waste**. The app displays the final decision, top three predicted classes, confidence and model inference latency. Click Clear to reset the interface. Stop the server with Ctrl+C.

The app does not require a GPU or a public hosting service. Internet access is not needed for inference once the dependencies and ONNX model are available. The model is loaded once into an ONNX Runtime inference session, with four intra-operation CPU threads.

## 5. Dataset and reproducibility

The current dataset combines photographs collected for the project with photographs supplied by another student group. It has 1,011 main images and 30 stress images. The main images were split using a fixed stratified random image split (seed 42, approximately 70/15/15). The stress images are stored separately.

| Class | Train | Validation | Test | Stress |
|---|---:|---:|---:|---:|
| Electronics | 64 | 14 | 13 | 4 |
| Glass | 119 | 25 | 26 | 3 |
| Metal | 145 | 31 | 31 | 4 |
| Organic_waste | 75 | 16 | 17 | 5 |
| Paper | 65 | 14 | 14 | 6 |
| Plastic | 143 | 31 | 30 | 7 |
| Reject | 96 | 21 | 21 | 1 |
| **Total** | **707** | **152** | **152** | **30** |

Use the existing final `data/metadata.csv` to reproduce the experiments. Do not regenerate splits or change the dataset between runs. If starting with an unassigned metadata file for the same dataset, `python -m src.split_dataset` creates the stratified split; preserve the resulting metadata.

Images are EXIF-oriented and converted to RGB. Evaluation uses resizing to 256 pixels on the shorter side, a 224 × 224 center crop and ImageNet normalization. Training uses random resized crops, flips and color jitter. The stronger augmentation experiment also uses random rotation and increased color variation.

The class counts are imbalanced; some collection metadata is incomplete. Splitting by image rather than by collector/session means near-duplicate leakage cannot be ruled out. Some classes are below the 150-photo target and the stress set is smaller than the 50-image target. The reported results should be interpreted with these limitations in mind.

## 6. Reproduce the experiments

Training seeds: **42, 123, 2026**. Each run saves its best checkpoint according to validation macro-F1. The dataset split remains fixed across all seeds.

### Baseline CNN

```powershell
python -m src.train
```

A CNN trained from scratch for 20 epochs per seed, batch size 32, Adam and learning rate 0.001.

### Transfer learning

```powershell
python -m src.train_transfer
```

MobileNetV3-Small initialized with ImageNet weights. First train the classifier with frozen features (10 epochs, LR 0.001), then unfreeze the last three feature blocks and fine-tune (15 epochs, LR 0.0001). Both stages use batch size 16 and Adam. Fine-tuning starts from the best frozen checkpoint for that seed. Initial pretrained weights may need to be downloaded.

### Ablation experiments

```powershell
python -m src.train_ablations
```

Three independent changes relative to standard fine-tuning, each run for 15 epochs with batch size 16, Adam, LR 0.0001 and all three seeds:

| Modification | Hypothesis |
|---|---|
| Stronger augmentation | Increased image variation improves generalization. |
| Dropout 0.5 instead of 0.2 | Stronger regularization reduces overfitting. |
| Class-weighted cross-entropy | Greater weight for minority classes improves recognition. |

Every ablation starts from the corresponding frozen checkpoint; the changes are not combined. Validation loss is unweighted in all runs. Class weights are calculated from the training set only.

### Select the confidence threshold and evaluate

```powershell
python -m src.select_threshold
python -m src.evaluate
python -m src.gradcam
```

The final checkpoint is `models/ablations/augmentation_seed_42.pth`. Threshold selection uses validation predictions only, targeting at least 90% selective accuracy and 50% coverage. Among qualifying thresholds, the highest coverage is preferred. Evaluation reports ordinary accuracy, macro-F1, per-class results, confusion matrices and threshold-based metrics separately for test and stress. Grad-CAM produces 10 correct and 10 incorrect test examples.

### Export, quantize and benchmark

```powershell
python -m src.export_onnx
```

The script exports the FP32 ONNX graph, verifies logits against PyTorch, performs static INT8 quantization with 105 training-only calibration images (15 per class), and benchmarks CPU inference using batch size 1, four threads and ten warm-up iterations. It reports model file size, median/mean latency, accuracy, macro-F1, coverage and selective accuracy. The test benchmark uses 152 images.

The FP32 ONNX model is the deployed variant because it preserved validation performance while the tested INT8 configuration substantially degraded accuracy. The INT8 model is retained as an experimental artifact.

## 7. Results

### Validation results across three seeds

Mean ± sample standard deviation; accuracy is expressed in percent and spread in percentage points. Values are measured at each run's best validation macro-F1 checkpoint.

| Configuration | Accuracy (%) | Macro-F1 |
|---|---:|---:|
| Baseline CNN | 39.48 ± 4.00 | 0.4181 ± 0.0411 |
| Frozen MobileNetV3 | 78.07 ± 2.12 | 0.8087 ± 0.0206 |
| Standard fine-tuning | 79.39 ± 1.90 | 0.8181 ± 0.0161 |
| Stronger augmentation | **81.14 ± 0.38** | **0.8342 ± 0.0042** |
| Increased dropout | 78.95 ± 2.37 | 0.8155 ± 0.0206 |
| Class weighting | 79.61 ± 1.74 | 0.8194 ± 0.0146 |

Stronger augmentation had the highest mean macro-F1 and lowest spread. Dropout did not improve mean F1; class weighting produced a small average improvement. These are descriptive comparisons, not evidence of statistical significance.

### Selected checkpoint (PyTorch GPU evaluation)

| Metric | Validation | Test | Stress |
|---|---:|---:|---:|
| Accuracy | 81.58% | 82.24% | 60.00% |
| Macro-F1 | 0.8378 | 0.8410 | 0.5500 |
| Coverage at 0.80 | 72.37% | 74.34% | 56.67% |
| Selective accuracy | 90.00% | 94.69% | 64.71% |

### CPU benchmark (test set)

| Variant | Size (MiB) | Median inference (ms) | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 5.95 | 8.25 | 82.89% | 0.8473 |
| ONNX FP32 | 5.84 | 1.30 | 82.89% | 0.8473 |
| ONNX INT8 | 1.77 | 4.60 | 19.08% | 0.1720 |

The CPU FP32 benchmark produced one more correct test prediction than the earlier GPU evaluation; the cause was not verified. Timing excludes image loading, preprocessing and interface overhead. The measured ONNX FP32 speedup over PyTorch FP32 was about 6.3× on the benchmark machine.

## 8. Experiment and inference tracking

MLflow records training parameters, per-epoch metrics, best checkpoints and training time, as well as evaluation, Grad-CAM and export artifacts. The Gradio app logs predicted classes, final decisions, confidence, threshold, probabilities and model latency under `Smart Waste Sorting - Inference`. Uploaded photographs are not logged to MLflow by the application.

Launch the dashboard from a second terminal in the same environment:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://localhost:5000. The app can log to the SQLite tracking store without the dashboard server running.

## 9. Reproducibility check and responsible use

A successful local application run and a 12-image manual demonstration have been performed. A separate fresh-clone run by another team member has not been confirmed. Before submission, capture dependency versions, include or provide access to the data, checkpoints and experiment log/artifacts, and verify these commands from a new checkout. Review image-sharing permissions and remove personal information before distributing the dataset.

This is an educational prototype, not an authoritative recycling guide. Follow local disposal regulations, especially for electronics, hazardous items and mixed materials. High confidence does not guarantee a correct prediction.

## 10. AI assistance disclosure

ChatGPT was used as a coding and documentation assistant for implementation suggestions, script drafts and revisions and debugging guidance. The team is responsible for reviewing the code, validating the results and understanding the submitted work.
