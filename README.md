# MAE-B: Enhancing Masked Autoencoders with BYOL-Based Predictive Learning

This repository contains the official PyTorch implementation of the thesis: **MAE-B: Enhancing Masked Autoencoders with BYOL-Based Predictive Learning for Robust Self-Supervised Brain MRI Segmentation**. 

Conducted at the Ateneo de Manila University (2026), this research introduces a computationally efficient, highly robust representation learner optimized for clinical deployment in resource-constrained environments. 

## Abstract Overview

The scarcity of densely annotated medical imaging data remains a critical bottleneck for clinical deep learning. While Self-Supervised Learning (SSL) paradigms like Masked Autoencoders (MAE) effectively learn local spatial representations, they often fail to capture the global semantic context required for complex diagnostic tasks. 

This project introduces **MAE-B**, a novel hybrid architecture that integrates the localized generative feature extraction of MAEs with the global semantic invariance of Bootstrap Your Own Latent (BYOL). Evaluated strictly on T2-weighted brain MRI scans from the BraTS benchmarks, MAE-B successfully mitigates the standard MAE's "regression to the mean" failure mode under heavy occlusion.

## Technology Stack

This framework was developed and evaluated using the following environment and dependencies:

* **Core Language:** Python 3.12.13
* **Deep Learning Framework:** PyTorch (2.10.0+cu128) and Torchvision (0.25.0+cu128)
* **Medical Image Processing:** Nibabel (5.4.2) for canonical reorientation and NIfTI handling
* **Vision Architectures:** Timm (0.4.12) for Vision Transformer (ViT) and ResNet backbones
* **Evaluation Metrics:** Scikit-Image (0.25.2) and SciPy (1.16.3)
* **Hardware Profile:** Optimized for consumer-grade training and evaluated on an NVIDIA A100 GPU via Google Colab