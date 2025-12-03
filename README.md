# PSC_VISAL: Chest X-Ray Pneumonia Classification using VISAL Loss Function

## 📋 Project Overview

This repository contains a comprehensive deep learning framework for classifying chest X-ray images into **NORMAL** and **PNEUMONIA** categories. The project implements and compares multiple state-of-the-art convolutional neural network architectures enhanced with a novel **VISAL (Variable margin Softmax Loss with Adaptive Learning)** loss function. The VISAL loss function incorporates class-adaptive margins and center-based regularization to improve classification performance, especially in imbalanced datasets.

## 🎯 Key Features

- **Multiple Architecture Support**: ResNet50, DenseNet121, and ResNeXt50 with CoaT (Convolutional Transformer) head
- **VISAL Loss Function**: Custom loss function with adaptive margins and center-based regularization
- **Class Imbalance Handling**: Weighted random sampling and class-adaptive margin adjustment
- **Comprehensive Evaluation**: Classification reports, confusion matrices, ROC curves, and Precision-Recall curves
- **Stratified Data Splitting**: 70% training, 20% validation, 10% test split maintaining class distribution
- **Transfer Learning**: Pre-trained ImageNet weights for all backbone architectures

## 📊 Dataset Information

- **Total Images**: 5,216 chest X-ray images
- **Classes**: 
  - NORMAL: 939 samples (training set)
  - PNEUMONIA: 2,712 samples (training set)
- **Data Split**: 
  - Training: 3,651 images (70%)
  - Validation: 521 images (20%)
  - Test: 1,044 images (10%)
- **Image Preprocessing**:
  - Resize to 224×224 pixels
  - Random horizontal flipping (data augmentation)
  - Normalization using ImageNet statistics

## 🏗️ Architecture Details

### 1. ResNet50 Architecture

```
ResNet50 Backbone (ImageNet pretrained)
    ↓
Global Average Pooling → 2048-dim features
    ↓
Linear Layer (2048 → 128) → Feature Embedding
    ↓
Linear Classifier (128 → 2 classes, no bias)
```

### 2. DenseNet121 Architecture

```
DenseNet121 Backbone (ImageNet pretrained)
    ↓
Global Average Pooling → 1024-dim features
    ↓
Linear Layer (1024 → 128) → Feature Embedding
    ↓
Linear Classifier (128 → 2 classes, no bias)
```

### 3. ResNeXt50 + CoaT (Convolutional Transformer) Architecture

```
ResNeXt50 Backbone (ImageNet pretrained)
    ↓
Feature Maps (2048 channels, 7×7 spatial size)
    ↓
1×1 Convolution (2048 → 128) → Projection
    ↓
Flatten to Tokens → Add CLS Token + Positional Embeddings
    ↓
Transformer Encoder (1 layer, 4 heads, 256 FFN)
    ↓
Extract CLS Token → Linear Classifier (128 → 2 classes)
```

## 🔬 VISAL Loss Function

The **VISAL (Variable margin Softmax Loss with Adaptive Learning)** loss function is a novel approach that combines:

1. **Class-Adaptive Angular Margins**: Different margins for different classes based on class frequency
   - More frequent classes get smaller margins
   - Less frequent classes get larger margins
   - Formula: `m_class = clamp(base_margin * (1 / class_count) / mean(inverse_counts), 0, 0.6)`

2. **Center-Based Regularization**: Maintains class centers in feature space
   - Dynamically updates class centers during training (exponential moving average, α=0.3)
   - Enforces minimum Euclidean distance between class centers (euclid_margin=1.2)

3. **Loss Components**:
   - Cross-entropy loss with margin-adjusted logits
   - Pairwise center separation loss (λ_e = 0.2)

### VISAL Hyperparameters

```python
SCALE_S = 30.0           # Scale factor for logits
BASE_MARGIN = 0.20       # Base margin value
LAMBDA_E = 0.2           # Weight for Euclidean margin loss
EUCLID_MARGIN = 1.2      # Minimum distance between class centers
```

## 📦 Dependencies

```python
torch >= 1.9.0
torchvision >= 0.10.0
numpy
scikit-learn
pandas
matplotlib
```

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/Deekshitmanisai/PSC_VISAL.git
cd PSC_VISAL
```

2. Install required packages:
```bash
pip install torch torchvision numpy scikit-learn pandas matplotlib
```

3. (Optional) For Google Colab:
```python
from google.colab import drive
drive.mount('/content/drive')
```

## 📖 Usage

### 1. Data Preparation

Organize your dataset in the following structure:
```
Chest_dataset/
├── NORMAL/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── PNEUMONIA/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

### 2. Configuration

Update the paths and hyperparameters in the notebook:

```python
DATA_DIR = "/path/to/Chest_dataset"
OUTPUT_DIR = "/path/to/save/models"
BATCH_SIZE = 32
FEAT_DIM = 128
LR = 1e-4
EPOCHS = 8
```

### 3. Training Models

#### Train ResNet50 with BCE Loss:
```python
run_experiment("resnet50", "bce")
```

#### Train ResNet50 with VISAL Loss:
```python
run_experiment("resnet50", "visal")
```

#### Train DenseNet121:
```python
run_dense_experiment("bce")
run_dense_experiment("visal")
```

#### Train ResNeXt50+CoaT:
```python
run_resnext_coat_experiment("bce")
run_resnext_coat_experiment("visal")
```

### 4. Evaluation

Load and evaluate a trained model:

```python
model = VISALNetResNet50(FEAT_DIM, num_classes).to(DEVICE)
model.load_state_dict(torch.load("path/to/model.pth", map_location=DEVICE))
yt, yp, yp_prob = predict(model, test_loader)
print(classification_report(yt, yp, target_names=class_names))
```

### 5. Visualization

Generate confusion matrices, ROC curves, and Precision-Recall curves for all models (see Cell 34, 38, 39 in the notebook).

## 📈 Results

### Model Performance Comparison

| Model | Loss Function | Precision | Recall | F1-Score | Accuracy |
|-------|---------------|-----------|--------|----------|----------|
| **ResNet50** | BCE | 0.98 | 0.98 | 0.98 | 0.98 |
| **ResNet50** | VISAL | 0.98 | 0.99 | 0.99 | 0.99 |
| **DenseNet121** | BCE | 0.98 | 0.99 | 0.99 | 0.99 |
| **DenseNet121** | VISAL | 0.98 | 0.98 | 0.98 | 0.99 |
| **ResNeXt50+CoaT** | BCE | 0.99 | 0.99 | 0.99 | 0.99 |
| **ResNeXt50+CoaT** | VISAL | 0.99 | 0.99 | 0.99 | 0.99 |

### Detailed Performance Metrics

#### ResNet50 + VISAL (Best Performance)
```
              precision    recall  f1-score   support

      NORMAL       0.96      1.00      0.98       268
   PNEUMONIA       1.00      0.99      0.99       776

    accuracy                           0.99      1044
   macro avg       0.98      0.99      0.99      1044
weighted avg       0.99      0.99      0.99      1044
```

#### ResNeXt50+CoaT + BCE (Highest Precision)
```
              precision    recall  f1-score   support

      NORMAL       0.99      0.99      0.99       268
   PNEUMONIA       1.00      0.99      1.00       776

    accuracy                           0.99      1044
   macro avg       0.99      0.99      0.99      1044
weighted avg       0.99      0.99      0.99      1044
```

## 🔍 Key Implementation Details

### Data Augmentation
- Random horizontal flipping during training
- Image normalization with ImageNet statistics: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]

### Class Imbalance Handling
- **Weighted Random Sampler**: Samples from minority class more frequently
- **Class Weights**: Inverse proportional to class frequency
- **VISAL Adaptive Margins**: Automatically adjusts margins based on class distribution

### Training Strategy
- **Optimizer**: Adam optimizer with learning rate 1e-4
- **Weight Decay**: 1e-6 (for DenseNet and ResNeXt+CoaT)
- **Early Stopping**: Model checkpointing based on validation F1-score
- **Device**: Automatic GPU detection with CUDA support

### Evaluation Metrics
- Classification Report (Precision, Recall, F1-score)
- Confusion Matrix
- ROC Curve with AUC score
- Precision-Recall Curve with Average Precision (AP)

## 📁 Project Structure

```
PSC_VISAL/
├── PSC (2).ipynb          # Main notebook with all code
├── README.md              # This file
└── (Model checkpoints saved during training)
    ├── resnet50_bce_best.pth
    ├── resnet50_visal_best.pth
    ├── densenet121_bce_best.pth
    ├── densenet121_visal_best.pth
    ├── resnext_coat_bce_best.pth
    └── resnext_coat_visal_best.pth
```

## 🔬 Technical Highlights

### VISAL Loss Function Benefits

1. **Handles Class Imbalance**: Adaptive margins ensure better learning for minority classes
2. **Feature Space Separation**: Center-based regularization maintains clear class boundaries
3. **Angular Margin**: Uses cosine similarity in normalized feature space for better discrimination

### CoaT (Convolutional Transformer) Architecture

- Combines convolutional feature extraction with transformer attention
- Lightweight design (1 transformer layer, 4 attention heads)
- CLS token mechanism for global feature aggregation
- Positional embeddings for spatial awareness

## 🎓 Methodology

1. **Stratified Splitting**: Maintains class distribution across train/val/test splits
2. **Transfer Learning**: Leverages ImageNet pretrained weights
3. **Feature Embedding**: Projects backbone features to 128-dimensional space
4. **Weighted Sampling**: Addresses class imbalance during training
5. **Model Selection**: Best model selected based on validation F1-score

## 📊 Visualization Features

The notebook includes comprehensive visualization code for:

- **Confusion Matrices**: Visual representation of classification performance
- **ROC Curves**: Receiver Operating Characteristic curves with AUC scores
- **Precision-Recall Curves**: Detailed view of model precision at different recall levels
- **Performance Comparison Tables**: Side-by-side comparison of all models

## 🔄 Future Improvements

- [ ] Support for multi-class classification
- [ ] Additional backbone architectures (EfficientNet, Vision Transformer)
- [ ] Hyperparameter tuning automation
- [ ] Model ensemble methods
- [ ] Grad-CAM visualization for interpretability
- [ ] Deployment scripts for inference

## 📝 Notes

- This project was developed in Google Colab environment
- Model checkpoints are saved to Google Drive (configure `OUTPUT_DIR` accordingly)
- Dataset paths are configured for Colab file system (update for local usage)
- All random seeds are set to 42 for reproducibility

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**Deekshit Mani Sai**

## 🙏 Acknowledgments

- PyTorch team for the deep learning framework
- torchvision for pretrained models
- scikit-learn for evaluation metrics
- The research community for the foundational architectures (ResNet, DenseNet, ResNeXt, CoaT)

---

**Note**: This project implements experimental loss functions and architectures. Results may vary based on dataset characteristics and computational resources.

