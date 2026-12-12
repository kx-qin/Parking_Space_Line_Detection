
# Parking Space Line Detection

A Deep Learning-Based Parking Space Line Detection System with Bird's-Eye View (BEV) Transformation and Geometric Corner Detection.

## Overview

This project implements a camera-based parking space line detection pipeline that combines deep learning-based segmentation and geometric analysis. It uses TwinLiteNet to extract parking-line features from input images, followed by BEV transformation and orthogonal line intersection detection to estimate parking-space corner positions.

The overall pipeline consists of three stages:

1. **Parking Line Segmentation:** Extracts parking-line features from camera images using TwinLiteNet.
2. **BEV Transformation:** Projects perspective-view segmentation results into a bird's-eye view representation.
3. **Geometric Corner Detection:** Detects orthogonal line intersections in BEV space to estimate parking-space corners.

## Pipeline

```text
Input Camera Image
        |
        v
  TwinLiteNet
        |
        v
Parking Line Segmentation
        |
        v
  BEV Transformation
        |
        v
Orthogonal Line Detection
        |
        v
Parking Space Corner Detection
        |
        v
 Visualization & Coordinate Output
```

## Features

- Deep learning-based parking-line segmentation.
- TwinLiteNet-based visual feature extraction.
- Perspective-to-BEV transformation.
- Inverse Perspective Mapping (IPM).
- Orthogonal line intersection detection.
- Parking-space corner localization.
- Image-based inference and visualization.
- ONNX model export and TensorRT inference support.

## Repository Structure

```text
Parking_Space_Line_Detection/
│
├── pretrained/
│   └── best.pth                  # Pretrained model weights
│
├── tools/
│   ├── demo.py                   # Demo utilities
│   └── precompute_stage2mask.py  # Stage-two mask preprocessing
│
├── model/                        # Network architecture
├── DataSet.py                    # Dataset loader
├── IOUEval.py                    # Evaluation metrics
├── const.py                      # Configuration parameters
├── loss.py                       # Loss functions
├── utils.py                      # Utility functions
│
├── train.py                      # Model training
├── val.py                        # Model validation
├── test_image.py                 # Image inference
├── test_trt.py                   # TensorRT inference
├── export.py                     # Model export
│
└── requirements.txt              # Dependencies
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/kx-qin/Parking_Space_Line_Detection.git
cd Parking_Space_Line_Detection
```

### 2. Create a Python Environment

```bash
conda create -n parking_detection python=3.8
conda activate parking_detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Pretrained Model

The pretrained model is available at:

```text
pretrained/best.pth
```

## Usage

### 1. Image Inference

Run the image-based detection script:

```bash
python test_image.py
```

Configure the input image, model checkpoint, camera parameters, and output paths in the corresponding configuration section of the script.

### 2. Model Training

```bash
python train.py
```

Before training, configure the dataset paths and training parameters according to your dataset.

### 3. Model Validation

```bash
python val.py
```

### 4. ONNX Export

```bash
python export.py
```

### 5. TensorRT Inference

```bash
python test_trt.py
```

## Detection Pipeline

The proposed pipeline converts image-based parking-line segmentation results into a BEV representation, where geometric relationships are more explicitly represented.

The main processing steps are:

- Extract parking-line features from RGB images.
- Generate parking-line segmentation masks.
- Transform the perspective-view results into BEV space.
- Detect orthogonal line structures and their intersections.
- Estimate parking-space corner coordinates.

## Applications

- Automated parking systems.
- Parking-space detection and localization.
- Intelligent vehicle perception.
- Autonomous parking assistance.
- Camera-based parking environment understanding.

## Acknowledgements

This project adopts TwinLiteNet as the segmentation backbone and extends the perception pipeline with BEV transformation and geometric corner detection.

## Author

**Kangxiong Qin**

GitHub: [kx-qin](https://github.com/kx-qin)

Project: [Parking Space Line Detection](https://github.com/kx-qin/Parking_Space_Line_Detection)
