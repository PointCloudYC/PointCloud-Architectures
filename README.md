# Point Cloud Architectures - implementations

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

Implementation of SOTA Point Cloud Deep Learning Networks Using TensorFlow(TF) 2 or Pytorch

Inspired by [Machine-Learning-Tokyo/CNN-Architectures](https://github.com/Machine-Learning-Tokyo/CNN-Architectures), this repo is to show how to implement SOTA point cloud deep learning-based networks with the tensorflow.keras Functional API based on the original paper. For each architecture there is:

- the paper in which the architecture was originally published where we highlighted the parts needed for the implementation
- a jupyter notebook with a step-by-step description of how to use this information to infer the structure of the model and code it
- a diagram of the model that corresponds to the architecture and the code structure

# Contents

- PointNet
[Notebook]

- PointNet++
[Notebook]

- KPConv
[Notebook]

- RandLA-Net
[Notebook]

# Resources
## PointNet family
- [charlesq34/pointnet](https://github.com/charlesq34/pointnet), official implementation in TF 1.
- [charlesq34/pointnet2](https://github.com/charlesq34/pointnet2), official implementation in TF 1.
- [yanx27/Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch)
- [fxia22/pointnet.pytorch](https://github.com/fxia22/pointnet.pytorch)
- [erikwijmans/Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch)

## KPConv
- [HuguesTHOMAS/KPConv](https://github.com/HuguesTHOMAS/KPConv), official implementation in TF 1.
- [HuguesTHOMAS/KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch), official implementation in Pytorch.

## RandLA-Net
- [QingyongHu/RandLA-Net)](https://github.com/QingyongHu/RandLA-Net), official implementation in TF 1.

## License

Original work and modifications in this repository are licensed under [MITNC-1.1 (MIT + No Capture)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`; source-available, not OSI Open Source). All text and data mining (TDM) rights under EU Directive 2019/790 Art. 4(3) and equivalent laws are reserved against Excluded Parties, while independent non-Excluded users retain ephemeral session rights under Section 2(d). Commits published prior to the adoption of `MITNC-1.1` remain governed by the repository's earlier MIT License.
