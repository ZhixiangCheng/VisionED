# EDMol
Official PyTorch-based implementation of Paper: **"Electron density image–driven foundation models for organic materials property prediction"**
![image](assets/EDMol_Fig1.svg)

## News
**[2025/10/11]** Repository installation completed.


## What is Molecular Electron Density Image?

Author Note: Inspired by the foundational principle of density functional theory (DFT), that the ground-state electron density uniquely determines all properties of a molecule—we propose a novel representation: the electron density (ED) image. Rather than relying solely on atomic coordinates or handcrafted features, the ED image directly encodes the quantum distribution of electrons in three-dimensional space, providing a rich, physically grounded view of molecular behavior. This formulation allows deep learning models to access fine-grained electronic information, such as charge localization, polarity, and orbital interactions, which are critical for predicting functional properties of organic materials.

The ED images constructed by EDMol is as follows:

<details>
  <summary>Click here to watch the ED images!</summary>

| <img src="./assets/demo/1.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/2.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/3.png" alt="" style="width: 224px;height: 224px;"> | <img src="./assets/demo/4.png" alt="" style="width: 224px;height: 224px;"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
</details>
