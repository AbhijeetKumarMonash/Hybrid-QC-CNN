# Strategic Hybrid Quantum-Classical CNN (QC-CNN) for Satellite Imagery

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Qiskit](https://img.shields.io/badge/Qiskit-%236929C4.svg?style=for-the-badge&logo=Qiskit&logoColor=white)

## 🎯 Objective
To design, implement, and validate a proof-of-concept AI model that integrates classical deep learning with quantum parameterized circuits. This project serves as a foundational prototype for university-level Quantum Computing specializations, demonstrating the practical integration of quantum layers into standard machine learning pipelines.

## 📖 Project Overview
This repository contains a Hybrid Image Classifier designed for strategic applications. Classical deep learning models (like CNNs) are exceptional at feature extraction but require massive computational resources as they scale. This architecture proposes replacing the final dense layers of a classical neural network with a **Quantum Variational Circuit (QVC)**.

Utilizing the **EuroSAT dataset** (satellite imagery), the model performs binary classification (e.g., Forest vs. Industrial zones). The pipeline processes high-resolution images using a classical framework, hands off the compressed latent data to a quantum simulation for complex pattern recognition, and returns a classical prediction.



## 🏗️ Technical Architecture
The pipeline consists of three interconnected modules:

### 1. Classical Feature Extraction (PyTorch)
* **Model:** A pre-trained `ResNet-18`.
* **Function:** The network analyzes the input image and reduces its high-dimensional pixel data into a compressed, low-dimensional latent vector matching the qubit count.
* **Advantage:** Leverages transfer learning and pre-computed feature extraction to save computational time while ensuring high-quality feature mapping.

### 2. The Quantum Layer (Qiskit Machine Learning)
* **Data Encoding (Feature Map):** The classical tensor is encoded into a quantum state using Qiskit’s `ZZFeatureMap`. This maps classical data points into a higher-dimensional quantum Hilbert space.
* **Quantum Processing (Ansatz):** The encoded data passes through a `RealAmplitudes` parameterized circuit. This consists of rotation and entanglement gates that act as the trainable "weights" of the quantum layer.
* **Measurement:** The circuit calculates the expectation values of the qubits (in the Pauli-Z basis) to collapse the quantum state back into classical numerical values.

### 3. The Hybrid Bridge
* **Integration:** Qiskit’s `TorchConnector` is utilized to wrap the quantum circuit, allowing PyTorch to treat the entire Qiskit process as a standard `torch.nn.Module`.
* **Optimization:** This bridge allows PyTorch's optimizer (Adam) to automatically calculate gradients and perform backpropagation *through* the quantum circuit using the parameter-shift rule, updating the parameterized gates alongside classical weights.

## 🚀 Training Optimization
To enable rapid prototyping and demonstration, this codebase utilizes a **Feature Extraction Speed-Up**. Instead of passing images through the massive ResNet-18 model during every epoch, the classical features are pre-computed and stored in a lightweight tensor. The quantum training loop then iterates exclusively over these compressed features, allowing 15+ epochs of quantum gradient descent to execute in seconds on a standard GPU or CPU.

## 💻 Getting Started

### 1. Install Dependencies
Ensure you have Python 3.8+ installed. Install the required stack via pip:
```bash
pip install torch torchvision qiskit qiskit-machine-learning qiskit-aer pylatexenc matplotlib
```

2. Execution
Run the provided Jupyter/Colab Notebook (Hybrid_QC_CNN_EuroSAT.ipynb). The notebook is divided into:

(1)Environment Setup & Library Orchestration

(2)Quantum Neural Network (QNN) Definition

(3)Hybrid Model Assembly

(4)EuroSAT Data Pipeline & Pre-processing

(5)Accelerated Hybrid Quantum Training Loop

🔮 Future Roadmap
Hardware Validation: Submit the trained circuit weights to an actual IBM Quantum backend (e.g., ibm_osaka or ibm_kyiv) via API to verify the model’s viability on physical NISQ devices.

Multi-class Scaling: Expand the qubit register to support multi-class classification across all 10 EuroSAT categories.
