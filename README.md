# Physics-Informed Pre-training on Efficient Electron-Density Images for Organic Material Property Prediction
Official PyTorch-based implementation of Paper: **"Physics-Informed Self-Supervised Learning on Efficient Electron-Density Images for Organic Material Property Prediction"**


[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## 📑 Table of Contents
- [✨ News](#-news)
- [🧪 Summary](#-summary)
- [⚙️ Environments](#️-environments)
- [🚀 Pipeline](#-pipeline)
  - [Stage 1: ED Image Generate](#stage-1-ed-image-generate)
  - [Stage 2: ESSOR Descriptor Generate](#stage-2-essor-descriptor-generate)
  - [Stage 3: Pre-training of VisionED](#stage-3-pre-training-of-VisionED)
  - [Stage 4: Fine-tuning on OPVs and Optical Dataset](#stage-4-finetuning-on-opvs-and-optical-dataset)

## ✨ News
**[2026/05/1]** VisionED is accepted at ICML 2026.

**[2025/10/11]** Repository installation completed.


## 🧪 Summary
In this work, we establish ED images as a unified, physically informative representation for organic materials modeling. By capturing electron distributions, ED images enable the model to learn electron-level molecular representations, which can be broadly applied to a variety of property prediction tasks in organic molecules. Building upon ED images, we propose VisionED, a transformer-based framework trained with self-supervised quantum-aware objectives. 

We make four key contributions:
- **Image-based ED Representation**: We construct a large-scale dataset of 2 million 6-shot ED images.
- **ESSOR Descriptor**: We propose a descriptor set named ESSOR, which encompasses five categories, including **E**lectronic, **S**hape, E**S**P, **O**rbital, and Ene**r**gy.
- **VisionED**: To fully leverage electron density information at multiple quantum scales, we introduce VisionED. 
- **Screen on Organic Materials**: VisionED offers practical value in virtual screening of OPV candidates.

<p align="center">
  <img src="assets/fig1.svg" width="800">
</p>


## ⚙️ Environments

#### 1. GPU environment

- **CUDA**: 11.6
- **OS**: Ubuntu 18.04


#### 2. Conda Environment Setup
```bash
# Create conda environment
conda create -n VisionED python=3.9
conda activate VisionED

# Install dependencies
pip install rdkit
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install timm==0.6.12
pip install tensorboard
pip install scikit-learn
pip install setuptools==59.5.0
pip install pandas
pip install torch-cluster torch-scatter torch-sparse torch-spline-conv -f https://pytorch-geometric.com/whl/torch-1.13.1%2Bcu116.html
pip install torch-geometric==1.6.0
pip install dgl-cu116
```



## 🚀 Pipeline

Per-training data can be accessed in following table:

| Name                | Download link                | Description                                                             |
| ------------------- |------------------------------|-------------------------------------------------------------------------|
| Pre-traing data | [200w_ED](https://pan.baidu.com/share/init?surl=VNoN8Uwo5XCyzk7z19X7Rg&pwd=yxy4) | DFT-computed electron density data. |
| ESSOR data | [ESSOR.csv](https://drive.google.com/file/d/1HK3KkdTwxJ58Glw8gejrIChhkm7CsHOl/view?usp=drive_link) | 69 quantum descriptors. |


## Stage1: ED Image Generate

Author Note: Inspired by the foundational principle of density functional theory (DFT), that the ground-state electron density uniquely determines all properties of a molecule—we propose a novel representation: the electron density (ED) image. Rather than relying solely on atomic coordinates or handcrafted features, the ED image directly encodes the quantum distribution of electrons in three-dimensional space, providing a rich, physically grounded view of molecular behavior. This formulation allows deep learning models to access fine-grained electronic information, such as charge localization, polarity, and orbital interactions, which are critical for predicting functional properties of organic materials.

#### 1. Generating 3D conformation for your data
We use RDKiT[<sup>1</sup>](#ref1) to generate a 3D conformation for each molecule if the molecules do not have a conformation.

#### 2. Generating ED and ESP cube
You can use Psi4[<sup>3</sup>](#ref3) to generate ED and ESP cube.
run command to get ED and ESP cube:
```bash
python data_preprocess/psi4/ed_generated_psi4.py
```

You can also use xtb[<sup>4</sup>](#ref4) and Multiwfn[<sup>5</sup>](#ref5) to get ED image.
```bash
python data_preprocess/ESSOR/smiles2ed.py
```

#### 3. Rendering ED image
We use PyMOL[<sup>2</sup>](#ref2) to render ED image. You can get it for free from [the link](https://pymol.org/2/).

```bash
python data_preprocess/ESSOR/smiles2ed.py
```

The ED images constructed by VisionED is as follows:
<details>
  <summary>Click here to watch the ED images!</summary>

| <img src="./assets/demo/1.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/2.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/3.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/4.png" alt="" style="width: 224px;height: 224px;"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
</details>


## Stage2: ESSOR Descriptor Generate
#### 1. Extract from Psi4 output file
Energy and orbital descriptors are directly extracted from the outputs of Psi4 during DFT calculation.
```bash
python data_preprocess/ESSOR/extract_psi4.py
```

#### 2. Compute by Multiwfn
The rest are computed using Multiwfn, an open-source wavefunction analysis tool that allows post-processing of quantum chemical data to derive electron density-based, ESP-based, and geometric properties. 
```bash
python data_preprocess/ESSOR/computer_ESSOR.py
python data_preprocess/ESSOR/process_ESSOR.py
```


## Stage3: Pre-training of VisionED

For example, you can use the following command to pretrain VisionED:

```bash
python pretrain.py \
--nodes=1 \
--ngpus_per_node=8 \
--model_name vit_small_patch16_224 \
--epochs 50 \
--batch 128 \
--lr 5e-3 \
--ngpu 8 \
--workers 16 \
--dataroot ../datasets/pretrain/ \
--dataset pretrain \
--log_dir ./logs/
```

We provide the weight files of the pre-trained VisionED as follows:
| Name             | Download link                                                                                              | Description                                                  |
| ---------------- |------------------------------------------------------------------------------------------------------------| ------------------------------------------------------------ |
| VisionED | [📥Download](https://drive.google.com/file/d/1JethOqU4wcsFWlZxsuQ_ta3TREHPdnqN/view?usp=drive_link) | EDDMol is trained  on 2 million ED images |




## Stage4: Fine-tuning on OPVs and Optical Dataset

All downstream task ED images data is publicly accessible:

| Benchmarks | #Datasets | #Task | Links                                                        |
| ---------- | --------- | ----- | ------------------------------------------------------------ |
| OPEP2       | 4        | 1     | [[OneDrive](https://drive.google.com/file/d/1ZdmsRdoL9xly31wxSb1UnUHyKkZdD2j5/view?usp=drive_link)] |
| HOPV15      | 4        | 1     | [[OneDrive](https://drive.google.com/file/d/1b5XTuM9RYkuByqPQze5N7Nu2nHRO44vl/view?usp=drive_link)] |
| Deep4Chem   | 4        | 1     | [[OneDrive](https://drive.google.com/file/d/1j3sheTmhjESQJbfKWMLEH02XArfWFVMk/view?usp=drive_link)] |

For example, you can use the following command to finetune VisionED:

```bash
# run on OPEP2 dataset
python finetune_opep2.py
--dataroot ./datasets/finetune/pce/OPEP2  \
--dataset OPEP2  \
--labe Jsc  \
--batch 16  \
--lr 5e-03 \
--epochs 25 \
--arch arch1 \
--resume ./ckpts/prerain/VisionED.pth \
--task_type regression \
--seed 0 \
--runseed 0 \
```


# Acknowledge

We would like to thank you for the following useful tools:

<div id="ref1">[1] Landrum G. RDKit: A software suite for cheminformatics, computational chemistry, and predictive modeling[J]. Greg Landrum, 2013, 8: 31.</div>

<div id="ref2">[2] DeLano W L. Pymol: An open-source molecular graphics tool[J]. CCP4 Newsl. Protein Crystallogr, 2002, 40(1): 82-92.</div>

<div id="ref3">[3] D. G. A. Smith. PSI4 1.4: Open-source software for high-throughput quantum chemistry[J]. The Journal of chemical physics, 2020, 152(18).</div>

<div id="ref4">[4] Bannwarth C. GFN2-xTB—An accurate and broadly parametrized self-consistent tight-binding quantum chemical method with multipole electrostatics and density-dependent dispersion contributions[J]. Journal of chemical theory and computation, 2019, 15(3): 1652-1671. </div>

<div id="ref5">[5] Lu T. Multiwfn: A multifunctional wavefunction analyzer[J]. Journal of computational chemistry, 2012, 33(5): 580-592.</div>
