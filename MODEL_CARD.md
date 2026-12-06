# Model Card — Smart Waste-Sorting Assistant

**Project:** Deep Learning (FMISB21502), Vilnius Tech  
**Model:** MobileNetV3-Small, partial fine-tuning with stronger augmentation  
**Selected checkpoint:** `models/ablations/augmentation_seed_42.pth`  
**Deployment artifact:** `models/onnx/waste_sorting_fp32.onnx`  
**Evaluation period:** December 2026

## 1. Intended use

The model is an educational prototype for assisting users with identifying the predominant material or category of a photographed waste item. It provides the three most probable classes and a confidence-based final decision. It is intended for ordinary photographs with a clearly visible primary item, not for sorting industrial waste, identifying hazardous substances, or determining legally correct disposal routes for every municipality.

## 2. Class definitions

The following operational definitions describe the intended categories. They are guidance for interpreting model outputs, not proof that every photograph was labeled using a formally audited protocol.

| Class | Definition and edge cases |
|---|---|
| Electronics | Electrical or electronic devices, parts and batteries. These may need dedicated collection rather than an ordinary bin. A cardboard package with a printed electronics image is not itself electronic waste. |
| Glass | Predominantly glass objects, such as glass bottles and jars. Mirrors, ceramics, drinking glasses and other special glass may have different local disposal requirements. |
| Metal | Predominantly metallic items, including cans and metal objects. Composite packaging and lids should be assessed according to their dominant identifiable material and local rules. |
| Organic_waste | Biodegradable food and plant waste, including peels and food scraps. The packaging around food is not organic waste. |
| Paper | Predominantly paper or cardboard, such as sheets and cartons. Greasy pizza boxes and coated paper cups may require different disposal depending on contamination and local rules. |
| Plastic | Predominantly plastic objects and packaging, such as bottles and containers. Mixed-material items and unidentifiable plastic types are not automatically recyclable. |
| Reject | Other, unsuitable or out-of-scope items, including items whose primary material does not clearly fit the six categories. |

**Unsure** is not a class. It is returned if the maximum softmax probability is below the selected confidence threshold, even if the top predicted class is Reject.

## 3. Model architecture and training

The backbone is TorchVision MobileNetV3-Small with ImageNet pretrained weights, chosen for its compact architecture and suitability for CPU inference. The final classifier outputs seven logits. Softmax converts logits into class scores. The class order is Electronics, Glass, Metal, Organic_waste, Paper, Plastic, Reject.

The training pipeline compares a scratch CNN with frozen and partially fine-tuned MobileNetV3. The final model starts from the best seed-42 frozen checkpoint and unfreezes the last three feature blocks. The selected fine-tuning variant uses stronger augmentation: random resized crop with scale 0.7–1.0, horizontal flip, rotation up to 15 degrees, brightness and contrast jitter of 0.25, and saturation jitter of 0.15.

| Setting | Final model |
|---|---|
| Input | RGB, 224 × 224 |
| Inference preprocessing | EXIF transpose, RGB conversion, resize shorter side to 256, center crop 224 |
| Normalization mean | [0.485, 0.456, 0.406] |
| Normalization standard deviation | [0.229, 0.224, 0.225] |
| Optimizer | Adam |
| Frozen stage | 10 epochs, LR 0.001 |
| Fine-tuning stage | 15 epochs, LR 0.0001 |
| Batch size | 16 |
| Loss | Unweighted cross-entropy |
| Classifier dropout | 0.2 |
| Precision | FP32 |
| Seeds | 42, 123, 2026 |
| Selected seed / epoch | 42 / 8 (fine-tuning stage) |

The augmentation configuration was selected using mean validation macro-F1 across three seeds; seed 42 had the highest validation macro-F1 within that configuration. Test and stress results did not determine the selected training configuration or confidence threshold.

## 4. Data provenance and collection

The final dataset consists of photographs collected for the project. Images are organized in seven class directories, with a separate stress directory. A CSV metadata file records paths, class labels, split and available information about collector, source group, device, location, lighting and session.

| Class | Train | Validation | Test | Main total | Stress |
|---|---:|---:|---:|---:|---:|
| Electronics | 64 | 14 | 13 | 91 | 4 |
| Glass | 119 | 25 | 26 | 170 | 3 |
| Metal | 145 | 31 | 31 | 207 | 4 |
| Organic_waste | 75 | 16 | 17 | 108 | 5 |
| Paper | 65 | 14 | 14 | 93 | 6 |
| Plastic | 143 | 31 | 30 | 204 | 7 |
| Reject | 96 | 21 | 21 | 138 | 1 |
| **Total** | **707** | **152** | **152** | **1,011** | **30** |

The split uses stratified random image assignment with seed 42, rather than grouping by collection session or collector. The validation split is used for model selection and threshold selection. Because near-identical photographs of the same item may occur across splits, the reported metrics may overestimate performance on independently collected photographs. Electronics, Organic_waste, Paper and Reject fall below the 150-photo target; the stress set falls below the 50-photo target. The training imbalance was investigated with a class-weighting ablation.

## 5. Evaluation results

Accuracy and macro-F1 describe the underlying seven-class classifier before abstention. Coverage is the share of predictions meeting the confidence threshold. Selective accuracy measures correctness among these accepted predictions only.

### Validation across seeds

| Configuration | Mean macro-F1 ± sample SD |
|---|---:|
| Baseline CNN | 0.4181 ± 0.0411 |
| Frozen MobileNetV3 | 0.8087 ± 0.0206 |
| Standard fine-tuning | 0.8181 ± 0.0161 |
| Stronger augmentation | **0.8342 ± 0.0042** |
| Increased dropout | 0.8155 ± 0.0206 |
| Class weighting | 0.8194 ± 0.0146 |

### Selected model — PyTorch GPU evaluation

| Metric | Validation | Test | Stress |
|---|---:|---:|---:|
| Images | 152 | 152 | 30 |
| Correct raw predictions | 124 | 125 | 18 |
| Accuracy | 81.58% | 82.24% | 60.00% |
| Macro-F1 | 0.8378 | 0.8410 | 0.5500 |
| Accepted predictions | 110 | 113 | 17 |
| Correct accepted predictions | 99 | 107 | 11 |
| Incorrect accepted predictions | 11 | 6 | 6 |
| Unsure predictions | 42 | 39 | 13 |
| Coverage | 72.37% | 74.34% | 56.67% |
| Selective accuracy | 90.00% | 94.69% | 64.71% |

### Per-class results

Rounded to two decimal places, as reported by the evaluation script.

| Class | Test precision | Test recall | Test F1 | Stress precision | Stress recall | Stress F1 |
|---|---:|---:|---:|---:|---:|---:|
| Electronics | 0.93 | 1.00 | 0.96 | 0.75 | 0.75 | 0.75 |
| Glass | 0.81 | 0.85 | 0.83 | 1.00 | 1.00 | 1.00 |
| Metal | 0.77 | 0.74 | 0.75 | 1.00 | 0.25 | 0.40 |
| Organic_waste | 0.89 | 1.00 | 0.94 | 0.60 | 0.60 | 0.60 |
| Paper | 0.76 | 0.93 | 0.84 | 0.00 | 0.00 | 0.00 |
| Plastic | 0.76 | 0.73 | 0.75 | 0.54 | 1.00 | 0.70 |
| Reject | 0.94 | 0.71 | 0.81 | 0.25 | 1.00 | 0.40 |

The most frequent test confusions were Metal → Glass (4), Metal → Plastic (4) and Glass → Metal (3). Similar container shapes, reflective surfaces and packaging are plausible contributing factors. On stress images, accuracy fell by 22.24 percentage points and macro-F1 by 0.2910. None of the six stress Paper images was correctly classified. The small stress sample and uneven class support limit confidence in individual stress metrics, especially Reject with one image.

## 6. Confidence and abstention

The threshold was selected on validation data from candidate values spaced by 0.05, with an additional 0.99 candidate. The rule maximized coverage while meeting a target selective accuracy of at least 90% and coverage of at least 50%. The selected value was 0.80.

| Threshold | Validation coverage | Validation selective accuracy |
|---:|---:|---:|
| 0.00 | 100.00% | 81.58% |
| 0.60 | 88.82% | 86.67% |
| 0.70 | 82.24% | 88.00% |
| 0.75 | 78.95% | 88.33% |
| **0.80** | **72.37%** | **90.00%** |
| 0.85 | 69.08% | 90.48% |
| 0.90 | 64.47% | 91.84% |
| 0.95 | 53.29% | 92.59% |
| 0.99 | 34.87% | 98.11% |

Softmax scores are not calibrated guarantees of correctness. On the stress set, six wrong predictions were still accepted at the selected threshold. The threshold should therefore not be treated as a guarantee of 90% accuracy in new conditions.

## 7. Explainability and known failure cases

Grad-CAM was applied to the predicted class using the last convolutional feature block, for ten correct and ten incorrect test predictions. The visualizations suggest that correctly classified images frequently receive attention on relevant object regions. Some wrong predictions emphasize labels, packaging, other objects or visually similar material features. A Glass → Metal example was predicted with 97.35% confidence, illustrating the risk of confident errors. Grad-CAM is a qualitative diagnostic, not proof of the causal reason for a decision.

Stronger augmentation raised mean validation macro-F1 from 0.8181 to 0.8342 and reduced the observed spread across seeds. This supports augmentation as a useful generalization improvement on the current split. Difficult inputs remain: unfamiliar viewpoints, mixed materials, cluttered backgrounds, reflective containers and ambiguous items.

## 8. Deployment and compression

ONNX Runtime executes the model on CPU. FP32 export verification produced a maximum absolute logit difference of 0.00000104 on a synthetic input. Static INT8 quantization used QDQ format, per-channel weights, Conv/Gemm/MatMul operators and 105 balanced training calibration images with deterministic inference preprocessing.

| Variant | Size (MiB) | Median CPU test latency (ms) | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 5.95 | 8.25 | 82.89% | 0.8473 |
| ONNX FP32 | 5.84 | 1.30 | 82.89% | 0.8473 |
| ONNX INT8 | 1.77 | 4.60 | 19.08% | 0.1720 |

The CPU benchmark used 152 test images, four threads, batch size 1 and ten warm-up iterations. Latency measures model execution only. PyTorch FP32 and ONNX FP32 matched aggregate CPU results on all three evaluated splits; the CPU test benchmark differs from the earlier GPU test evaluation by one correct prediction. The exact cause was not established.

The tested INT8 configuration reduced ONNX file size by about 70%, but it was slower than ONNX FP32 and incurred a severe accuracy loss. Validation macro-F1 was 0.1607 for INT8 versus 0.8378 for ONNX FP32. Therefore, the INT8 accuracy cost is unacceptable and **ONNX FP32 is deployed**. No exact cause of the quantization failure has been established.

A manual Gradio test on 12 images, as assessed by the operator, produced 10 correct raw predictions, eight accepted correct predictions and four Unsure responses. This corresponds to 83.33% raw accuracy, 66.67% coverage and 100% selective accuracy in that small demonstration only. It is not an independent formal evaluation. The application logs inference metadata to MLflow without intentionally logging uploaded images there.