
<div align="center">

<!-- Light Green Animated Header -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:e8f5e9,50:a5d6a7,100:66bb6a&height=260&section=header&text=PlantDiseaseNet-Edge&fontSize=55&fontColor=1b5e20&animation=fadeIn&fontAlignY=38&desc=39--Class%20Plant%20Disease%20Classification%20%7C%20CNN%20%2B%20Attention%20%7C%20Edge%20Deployment%20%7C%20PlantVillage%20Dataset&descSize=15&descAlignY=58&descColor=2e7d32" />

<!-- Green Badges -->
<p>
  <img src="https://img.shields.io/badge/🌿_Agricultural_AI-Plant%20Disease-2e7d32?style=for-the-badge&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/🎯_39_Classes-PlantVillage-43a047?style=for-the-badge&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/⚡_Edge_Accuracy-98.85%25-66bb6a?style=for-the-badge&labelColor=e8f5e9" />
</p>

<p>
  <img src="https://img.shields.io/badge/CNN%2BAttention-Custom_Architecture-2e7d32?style=for-the-badge&logo=pytorch&logoColor=2e7d32&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/ONNX-FP32_%7C_FP16-43a047?style=for-the-badge&logo=onnx&logoColor=43a047&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/Edge-Raspberry%20Pi%205-66bb6a?style=for-the-badge&logo=raspberrypi&logoColor=66bb6a&labelColor=e8f5e9" />
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.9+-2e7d32?style=flat-square&logo=python&logoColor=2e7d32&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-43a047?style=flat-square&logo=pytorch&logoColor=43a047&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-1.15+-66bb6a?style=flat-square&logo=onnx&logoColor=66bb6a&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/FPS-172.6%20(FP32)-2e7d32?style=flat-square&labelColor=e8f5e9" />
  <img src="https://img.shields.io/badge/Latency-5.8ms-43a047?style=flat-square&labelColor=e8f5e9" />
</p>

</div>

---

## 📜 Research Overview

> **PlantDiseaseNet-Edge: A Lightweight CNN-Attention Framework for Real-Time 39-Class Plant Disease Classification on Edge Hardware**

This repository presents a complete deep learning pipeline for automated plant disease detection across **39 distinct crop-pathogen categories** using the **PlantVillage dataset**. The framework combines a custom **CNN + Spatial Attention** architecture with systematic benchmarking of six state-of-the-art backbones (ResNet-50, VGG-19, DenseNet-121, EfficientNet-B0/B4), followed by ONNX quantization and real-time edge deployment on **Raspberry Pi 5**.

The system achieves **98.85% test accuracy** with **172.6 FPS** on FP32 edge inference, demonstrating that high-precision agricultural AI can operate autonomously in field conditions without cloud dependency.

**Key Contributions:**
- 🌿 **39-Class Taxonomy**: Comprehensive coverage of Apple, Corn, Grape, Potato, Tomato, and 14 other crop species with healthy/disease states
- 🧠 **CNN + Attention Architecture**: Custom lightweight backbone with spatial attention modules for disease lesion localization
- ⚡ **Edge-Optimized Deployment**: FP32/FP16 ONNX conversion with <6ms latency on Raspberry Pi 5
- 📊 **Systematic Benchmarking**: 6-model comparison with training curves, confusion matrices, and accuracy-time tradeoff analysis

---

## 🏗️ System Architecture

<div align="center">

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    🌿 PlantDiseaseNet-Edge Pipeline                       │
│                                                                         │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐     │
│  │  PlantVillage     │───▶│  Preprocessing  │───▶│  Data Augment.  │     │
│  │  39 Classes       │    │  Resize 224×224 │    │  Rotation/Flip  │     │
│  │  ~50K Images      │    │  Normalize      │    │  ColorJitter    │     │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘     │
│           │                                                            │
│           ▼                                                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │              🧠 Model Training & Benchmarking                    │   │
│  │                                                                   │   │
│  │   CustomCNN+Attn  │  ResNet50  │  VGG19_BN  │  DenseNet121      │   │
│  │   EfficientNet-B0 │  EfficientNet-B4                      │   │
│  │                                                                   │   │
│  │   • Transfer Learning (ImageNet)                                │   │
│  │   • Class-Weighted Loss (imbalanced dataset)                    │   │
│  │   • Early Stopping + ReduceLROnPlateau                          │   │
│  │   • Mixed Precision (AMP) Training                              │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│           │                                                            │
│           ▼                                                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │              ⚡ ONNX Quantization & Edge Deployment               │   │
│  │  • FP32 Export (19.4 MB) → 172.6 FPS, 5.8ms latency              │   │
│  │  • FP16 Export (9.8 MB) → 106.9 FPS, 9.4ms latency              │   │
│  │  • Raspberry Pi 5 + ONNX Runtime CPU inference                  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│           │                                                            │
│           ▼                                                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │              📊 Evaluation & Visualization                         │   │
│  │  • Confusion Matrix (39×39 normalized)                            │   │
│  │  • Classification Report (per-class precision/recall/F1)          │   │
│  │  • Accuracy vs Training Time scatter analysis                   │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

</div>

---

## 🌿 Dataset: PlantVillage (39 Classes)

The [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset) is the largest open-access repository of labeled plant disease images, curated for agricultural AI research.

| Crop | Disease Classes | Healthy Class |
|:---|:---|:---:|
| **Apple** | Apple_scab, Black_rot, Cedar_apple_rust | ✅ |
| **Blueberry** | — | ✅ |
| **Cherry** | Powdery_mildew | ✅ |
| **Corn** | Cercospora_leaf_spot, Common_rust, Northern_Leaf_Blight | ✅ |
| **Grape** | Black_rot, Esca_(Black_Measles), Leaf_blight | ✅ |
| **Orange** | Haunglongbing_(Citrus_greening) | — |
| **Peach** | Bacterial_spot | ✅ |
| **Pepper (Bell)** | Bacterial_spot | ✅ |
| **Potato** | Early_blight, Late_blight | ✅ |
| **Raspberry** | — | ✅ |
| **Soybean** | — | ✅ |
| **Squash** | Powdery_mildew | — |
| **Strawberry** | Leaf_scorch | ✅ |
| **Tomato** | Bacterial_spot, Early_blight, Late_blight, Leaf_Mold, Septoria_leaf_spot, Spider_mites, Target_Spot, Yellow_Leaf_Curl_Virus, Mosaic_virus | ✅ |
| **Background** | Without leaves | — |

**Total: 38 plant classes + 1 background = 39 classes**

---

## 🧠 Model Zoo & Benchmarking

<div align="center">

| Model | Test Accuracy | Val Accuracy | Training Time | Params | Best For |
|:---|:---:|:---:|:---:|:---:|:---|
| **ResNet-50** | **99.39%** | 99.40% | 171.4 min | 25.6 M | Accuracy-critical deployment |
| **EfficientNet-B0** | 99.10% | 99.15% | 174.0 min | 5.3 M | Efficiency-accuracy balance |
| **VGG-19 (BN)** | 99.30% | 99.35% | 198.5 min | 143.7 M | Feature extraction tasks |
| **DenseNet-121** | 97.80% | 98.00% | 170.1 min | 8.1 M | Parameter-constrained training |
| **EfficientNet-B4** | 94.90% | 95.20% | 165.5 min | 19.3 M | Higher resolution inputs |
| **CustomCNN+Attn** | 96.40% | 96.80% | **256.1 min** | 2.1 M | **Edge-first lightweight** |

</div>

> **Selected for Edge Deployment**: CustomCNN+Attention — optimal accuracy-to-parameter ratio for embedded inference.

---

## ⚡ Edge Deployment Results (Raspberry Pi 5)

<div align="center">

| Precision | Model Size | Accuracy | Macro F1 | Mean Latency | P95 Latency | FPS | RAM |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **FP32** | 19.4 MB | **98.85%** | **98.72%** | **5.8 ms** | **6.2 ms** | **172.6** | 523.7 MB |
| **FP16** | 9.8 MB | 98.85% | 98.72% | 9.4 ms | 10.7 ms | 106.9 | 536.2 MB |

</div>

### Confusion Matrix Analysis
- **Perfect classification** (1.00) on 28/39 classes including Apple_scab, Black_rot, Blueberry_healthy, Cherry_healthy, Corn_healthy, Grape_healthy
- **Strong performance** (>0.95) on Tomato diseases: Bacterial_spot (0.98), Late_blight (1.00), Leaf_Mold (1.00), Septoria_leaf_spot (1.00), Target_Spot (0.94), Yellow_Leaf_Curl_Virus (0.98), Mosaic_virus (0.95)
- **Minor confusion**: Corn_Northern_Leaf_Blight (0.82 vs Cercospora 0.18), Tomato_Early_blight (0.87 vs Late_blight 0.04)

---

## 📂 Repository Structure

```
PlantDiseaseNet-Edge/
├── 📁 Dataset/                    # PlantVillage 39-class organized images
│   ├── Apple___Apple_scab/
│   ├── Tomato___Early_blight/
│   └── ... (39 class folders)
├── 📁 Edge_Deployment_Weight/    # ONNX quantized models
│   ├── cnn_attention_fp32.onnx   # 19.4 MB, 172.6 FPS
│   └── cnn_attention_fp16.onnx   # 9.8 MB, 106.9 FPS
├── 📁 Plots/                      # Generated visualizations
│   ├── confusion_matrix_fp16.png
│   ├── confusion_matrix_fp32.png
│   └── model_comparison.png
├── 📄 plant.py                    # Main training & benchmarking script
├── 📄 pi5.py                      # Raspberry Pi 5 ONNX inference + evaluation
├── 📄 convert.py                  # CSV-to-folder dataset organizer
├── 📄 Custom_Cnn.py               # Custom CNN+Attention architecture
├── 📄 ResNet_18.py                # ResNet-18 implementation
├── 📄 ResNet_50.PY                # ResNet-50 with bottleneck
├── 📄 VGG19.PY                    # VGG-19 BatchNorm
├── 📄 DenseNet_121.py             # DenseNet-121 dense connectivity
├── 📄 EffecientNet_b4.py          # EfficientNet-B4 compound scaling
├── 📄 results_fp32.json           # FP32 benchmark metrics
├── 📄 results_fp16.json           # FP16 benchmark metrics
├── 📄 requirements.txt
└── 📄 README.md                   # This documentation
```

---

## 🚀 Quick Start

### Training (GPU Recommended)
```bash
git clone https://github.com/Akbeherab/PlantDiseaseNet-Edge.git
cd PlantDiseaseNet-Edge

pip install -r requirements.txt

# Train all 6 models with comparison
python plant.py

# Or train specific model
python Custom_Cnn.py --epochs 30 --batch_size 32
```

### Edge Inference (Raspberry Pi 5)
```bash
# Place ONNX model and test dataset
python pi5.py

# Output: results_fp32.json, confusion_matrix_fp32.png, classification report
```

### Dataset Organization
```bash
# Convert CSV label file to class folders
python convert.py --csv train.csv --images ./images --output ./Dataset
```

---

## 📦 Requirements

```txt
torch>=2.0.0
torchvision>=0.15.0
onnx>=1.14.0
onnxruntime>=1.15.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=10.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
psutil>=5.9.0
```

---

## 🔮 Future Directions

- [ ] **Attention Visualization**: Grad-CAM heatmaps for disease lesion localization
- [ ] **Mobile App**: Flutter-based real-time leaf scanner for farmers
- [ ] **Federated Learning**: Multi-region model updates without centralizing crop data
- [ ] **Additional Crops**: Extend to rice, wheat, and sugarcane diseases
- [ ] **Drone Integration**: Aerial hyperspectral imaging for field-scale detection

---

## 👨‍🔬 Author

<div align="center">

**Amit Kumar Behera**

**Research Interests:** Edge AI · Agricultural Intelligence · Medical Imaging · Embedded Computer Vision · Quantized Inference

<p>
  <a href="https://www.linkedin.com/in/amit-behera9/">
    <img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white&labelColor=e8f5e9" />
  </a>
  <a href="https://scholar.google.com/citations?user=IjqXBEoAAAAJ">
    <img src="https://img.shields.io/badge/Google%20Scholar-4285F4?style=for-the-badge&logo=google-scholar&logoColor=white&labelColor=e8f5e9" />
  </a>
  <a href="https://orcid.org/0009-0004-6970-9357">
    <img src="https://img.shields.io/badge/ORCID-A6CE39?style=for-the-badge&logo=orcid&logoColor=white&labelColor=e8f5e9" />
  </a>
</p>

</div>

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:e8f5e9,50:a5d6a7,100:66bb6a&height=120&section=footer&text=&fontSize=0" />

<p><i>"Intelligence at the edge. Sustainability in every field."</i></p>

</div>
