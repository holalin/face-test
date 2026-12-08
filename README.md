# DINOv3 Facial Expression Recognition

A lightweight, real-time 7-class facial expression recognition prototype using frozen **DINOv3 (ViT-S/16)** visual representations and a **logistic regression** linear probe, evaluated on **RAF-DB** and deployed with real-time webcam inference.

## Overview

- **Backbone**: Pretrained DINOv3 ViT-S/16 (`hidden_size=384`, 12 layers, 4 register tokens, frozen during training). Global image representation is extracted from the CLS token (`last_hidden_state[:, 0, :]`).
- **Classifier**: Multinomial Logistic Regression (`scikit-learn`, `max_iter=1000`) trained on extracted 384-dim features.
- **Real-time Inference**: OpenCV webcam pipeline with Haar cascade face detection and **10-frame moving-average probability smoothing** to stabilize predictions.
- **Personal Data Collection**: Interactive webcam capture script (`collect_personal_dataset.py`) for collecting labeled facial crops (classes 1–7).

## Evaluation Results (RAF-DB)

Evaluated on the standard RAF-DB split (**12,271** training / **3,068** test images across 7 basic expressions):

- **Training Accuracy**: 82.3%
- **Test Accuracy**: **76.8%**
- **Macro-F1**: 0.662 | **Weighted-F1**: 0.764

| ID | Emotion  | Train Samples | Test Samples | Precision | Recall | F1-score |
|----|----------|---------------|--------------|-----------|--------|----------|
| 1  | Surprise | 1,290         | 329          | 0.735     | 0.723  | 0.729    |
| 2  | Fear     | 281           | 74           | 0.574     | 0.473  | 0.519    |
| 3  | Disgust  | 717           | 160          | 0.474     | 0.344  | 0.399    |
| 4  | Happy    | 4,772         | 1,185        | 0.880     | 0.905  | 0.893    |
| 5  | Sad      | 1,982         | 478          | 0.694     | 0.707  | 0.701    |
| 6  | Angry    | 705           | 162          | 0.629     | 0.679  | 0.653    |
| 7  | Neutral  | 2,524         | 680          | 0.738     | 0.744  | 0.741    |

*Observation*: Performance is highest on Happy (0.893 F1) and lowest on minority/subtle classes such as Disgust (0.399 F1) and Fear (0.519 F1), reflecting severe class imbalance in RAF-DB and the inherent ambiguity of facial expressions alone.

## Repository Structure

```text
newff/
├── dinov3_features.py           # Extract 384-dim DINOv3 CLS features to .npy
├── test1.py                     # Train and evaluate Logistic Regression classifier
├── predict.py                   # Real-time webcam recognition with 10-frame smoothing
├── collect_personal_dataset.py  # Webcam tool for collecting custom facial crops
├── emotion_classifier.pkl       # Trained linear classifier on RAF-DB features
└── environment.txt              # Conda/pip dependency list
```

## Quick Start

1. **Install dependencies** (Python 3.10, PyTorch, Transformers >= 4.56, scikit-learn, OpenCV):
   ```bash
   pip install torch transformers scikit-learn opencv-python pillow numpy joblib
   ```
2. **Prepare local DINOv3 weights** in `newff/model/` (`config.json`, `model.safetensors`, `preprocessor_config.json`).
3. **Extract features** (optional — pre-extracted RAF-DB `.npy` features are included):
   ```bash
   python newff/dinov3_features.py
   ```
4. **Train and evaluate classifier**:
   ```bash
   python newff/test1.py
   ```
5. **Run real-time webcam inference** (press `q` to quit):
   ```bash
   python newff/predict.py
   ```
