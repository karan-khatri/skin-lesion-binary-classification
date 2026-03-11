# Skin Lesion Binary Classification — Computer Vision Project

A computer vision pipeline that classifies dermoscopic skin lesion images as either **Melanoma (malignant)** or **Melanocytic Nevus (benign)** using classical image processing techniques and machine learning classifiers.

Built as part of the Computer Vision 2025-26 course assignment.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
  - [1. Lesion Segmentation](#1-lesion-segmentation)
  - [2. Image Pre-processing](#2-image-pre-processing)
  - [3. Feature Extraction](#3-feature-extraction)
  - [4. Classification](#4-classification)
- [Extracted Features](#extracted-features)
- [Models](#models)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Clinical Background](#clinical-background)

---

## Overview

Dermoscopic images contain subtle visual patterns that can help distinguish benign moles from malignant melanoma. This project implements an end-to-end pipeline that:

1. Isolates the lesion from surrounding skin via segmentation
2. Enhances image quality through pre-processing
3. Extracts clinically motivated features based on the **ABCD rule of dermoscopy**
4. Trains and evaluates multiple ML classifiers on those features

---

## Dataset

**ISIC 2019 Training Dataset**  
Source: [Kaggle — andrewmvd/isic-2019](https://www.kaggle.com/datasets/andrewmvd/isic-2019)

The full dataset covers nine diagnostic categories. This project filters it down to only two:

| Label | Class | Value |
|-------|-------|-------|
| `MEL` | Melanoma (malignant) | `1` |
| `NV`  | Melanocytic Nevus (benign mole) | `0` |

Ground truth labels are loaded from `ISIC_2019_Training_GroundTruth.csv`. Images are sourced from the `ISIC_2019_Training_Input/` directory.

---

## Pipeline

### 1. Lesion Segmentation

The lesion is isolated from the background skin using HSV color space analysis:

- Convert the image to **HSV** and extract the **Saturation channel**, which highlights pigmented lesions against the surrounding skin
- Apply **Otsu's automatic binary thresholding** to separate lesion from background without manual tuning
- Apply **morphological opening** (erosion + dilation) to remove noise and small artifacts from the mask

```python
def get_lesion_mask(img_rgb):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:,:,1]
    _, mask = cv2.threshold(s_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5,5), np.uint8)
    clean_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return clean_mask
```

### 2. Image Pre-processing

Once the lesion is isolated, the following steps improve image quality:

- **Lesion isolation**: Apply the binary mask via bitwise AND to remove background skin
- **Noise & hair reduction**: Median blur (`5×5` kernel) to suppress impulsive noise and fine hair artifacts
- **Contrast enhancement**: Convert to YUV color space and apply histogram equalization on the **Y (Luminance) channel** to improve structural visibility while preserving color information

```python
def preprocess_image(img_rgb, mask):
    segmented_mole = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
    denoised = cv2.medianBlur(segmented_mole, 5)
    yuv = cv2.cvtColor(denoised, cv2.COLOR_RGB2YUV)
    yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
```

### 3. Feature Extraction

Eight handcrafted features are extracted from both the segmentation mask and the pre-processed image, directly motivated by the clinical ABCD criteria:

| Feature | Captures | Clinical Link |
|---------|----------|---------------|
| `asymmetry` | Shape asymmetry across horizontal and vertical axes | **A** — Asymmetry |
| `compactness` | Perimeter² / (4π × Area) — measures roundness | **B** — Border |
| `solidity` | Contour area vs. convex hull area | **B** — Border |
| `edge_complexity` | Perimeter / √Area — irregular edge indicator | **B** — Border |
| `color_variance` | Standard deviation of pixel intensities in lesion | **C** — Color |
| `mean_intensity` | Mean pixel intensity within lesion | **C** — Color |
| `blue_white_veil` | Fraction of lesion pixels in the blue-white HSV range | **C** — Color |
| `entropy` | Information entropy of intensity histogram | Texture complexity |
| `area` | Total lesion pixel count (proxy for diameter) | **D** — Diameter |

### 4. Classification

The extracted features are used to train and evaluate four ML classifiers:

- All models are trained on an 80/20 train-test split
- Features are standardized using `StandardScaler` before training
- Class imbalance is handled via `class_weight='balanced'` where supported

---

## Models

| Model | Key Configuration |
|-------|------------------|
| **Random Forest** | 500 estimators, `class_weight='balanced'` |
| **SVM** | RBF kernel, `class_weight='balanced'` |
| **Logistic Regression** | L2 penalty, `class_weight='balanced'`, max 1000 iterations |
| **MLP Neural Network** | Hidden layers: (64, 32), max 500 iterations |

Each model is evaluated with:
- Overall accuracy
- Precision, Recall, F1-score (per class)
- Confusion matrix heatmap

---

## Project Structure

```
.
├── computer-vision-project.ipynb   # Main notebook with full pipeline
├── requirements.txt                   # Python dependencies
└── README.md
```

> **Note:** The ISIC 2019 dataset is not included in this repository. Download it separately from Kaggle (see [Dataset](#dataset) section). The notebook is originally structured for the Kaggle environment (paths under `/kaggle/input/` and `/kaggle/working/`).

---

## Setup & Installation

### Prerequisites

- Python 3.8+
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Key libraries used:**

| Library | Purpose |
|---------|---------|
| `opencv-python` | Image processing, segmentation, feature extraction |
| `numpy` | Numerical operations |
| `pandas` | Dataset management |
| `scikit-learn` | ML models, scaling, evaluation |
| `matplotlib` / `seaborn` | Visualization and confusion matrices |
| `tqdm` | Progress tracking during batch processing |

---

## Usage

1. Download the ISIC 2019 dataset from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/isic-2019) and update the `dataset_path` and `image_base_path` variables in the notebook to point to your local paths.

2. Open the notebook:

```bash
jupyter notebook computer-vision-project-1.ipynb
```

3. Run the cells in order:
   - **Cells 1–2**: Import libraries
   - **Cell 4**: Load and filter the ground truth CSV
   - **Cells 5–6**: Define segmentation and pre-processing functions
   - **Cell 7**: Visualize segmentation and pre-processing on a sample image
   - **Cells 8–9**: Define and bundle feature extraction functions
   - **Cell 10**: Generate and save the cleaned label CSV
   - **Cell 11**: Run the full feature extraction pipeline over the dataset
   - **Cell 12**: Load features, split data, and scale features
   - **Cells 13–16**: Train and evaluate each classifier

---

## Clinical Background

This project is grounded in the **ABCD rule of dermoscopy**, a widely used clinical framework for assessing skin lesions:

| Criterion | Benign Nevus | Melanoma |
|-----------|-------------|---------|
| **A**symmetry | Symmetric shape | Asymmetric across one or both axes |
| **B**order | Smooth, well-defined edges | Notched, blurred, or irregular edges |
| **C**olor | Uniform (1–2 shades of brown) | Multiple colors: brown, black, red, white, blue |
| **D**iameter | Typically smaller | Larger or growing |

Each extracted feature in this project maps to one or more of these clinical criteria, making the feature set both interpretable and medically motivated.
