# Electron density image–driven foundation models for organic materials property prediction
Official PyTorch-based implementation of Paper: **"Electron density image–driven foundation models for organic materials property prediction"**


[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## 📑 Table of Contents
- [✨ News](#-news)
- [🧪 Summary](#-summary)
- [⚙️ Environments](#️-environments)
- [🚀 Pipeline](#-pipeline)
  - [Stage 1: ED Image Generate](#stage-1-ed-image-generate)
  - [Stage 2: ESSOR Descriptor Generate](#stage-2-essor-descriptor-generate)
  - [Stage 3: Pre-training of EDMol](#stage-3-pre-training-of-edmol)
  - [Stage 4: Fine-tuning on OPVs and Optical Dataset](#stage-4-finetuning-on-opvs-and-optical-dataset)

## ✨ News
**[2025/10/11]** Repository installation completed.


## 🧪 Summary

<p align="center">
  <img src="assets/EDMol_Fig1.svg" width="800">
</p>

## ED Image Generate

Author Note: Inspired by the foundational principle of density functional theory (DFT), that the ground-state electron density uniquely determines all properties of a molecule—we propose a novel representation: the electron density (ED) image. Rather than relying solely on atomic coordinates or handcrafted features, the ED image directly encodes the quantum distribution of electrons in three-dimensional space, providing a rich, physically grounded view of molecular behavior. This formulation allows deep learning models to access fine-grained electronic information, such as charge localization, polarity, and orbital interactions, which are critical for predicting functional properties of organic materials.

The ED images constructed by EDMol is as follows:

<details>
  <summary>Click here to watch the ED images!</summary>

| <img src="./assets/demo/1.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/2.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/3.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/4.png" alt="" style="width: 224px;height: 224px;"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
</details>


