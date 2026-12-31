# CCPoint: Contrasting Corrupted Point Clouds for Self-Supervised Representation Learning
This repository contains the official code release of [**CCPoint: Contrasting Corrupted Point Clouds for Self-Supervised Representation Learning**](https://ieeexplore.ieee.org/document/11153700) (IEEE TMM 2025).

## Introduction
In this work, we propose a novel SSL paradigm for point cloud representation learning, called CCPoint, which incorporates a novel form of data corruption as a negative augmentation strategy.

<img src="./figure/CCPoint.png" align="center" width="100%">


## 1. Installation

PyTorch >= 1.10.0;
Python >= 3.7;
CUDA >= 11.1;

```
# Quick Start
conda create -n ccpoint python=3.8 -y
conda activate ccpoint

conda install pytorch==1.10.0 torchvision==0.11.0 cudatoolkit=11.3 -c pytorch -c nvidia
```

```
# Install basic required packages
pip install h5py numpy scikit-learn scipy tqdm plyfile timm open3d

# Chamfer Distance
cd ./extensions/chamfer_dist && python setup.py install --user
```

## 2. Data Preparation
We use ShapeNet, ScanObjectNN, ModelNet40 and ShapeNetPart in this work. See [DATASET.md](./DATASET.md) for details.


## 3. CCPoint Pre-training
Run the following command to pre-train the DGCNN model on ShapeNet:
```
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py --exp exp --batch_size 32 --world_size 4 --corrupt_affine affine_r5 \
--corrupt_extra random_masking --extra_level 4 --epoch 100 --master_port 12345
```

PointNet++
```
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py --exp exp --batch_size 32 --world_size 4 --corrupt_affine affine_r5 \
--corrupt_extra random_masking --extra_level 4 --epoch 100 --master_port 12345 --model pointnet_cls
```

DGCNN (ShapeNet Part Segmentation)
```
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py --exp exp --batch_size 64 --world_size 4 --corrupt_affine affine_r5 \
--corrupt_extra random_masking --extra_level 4 --epoch 100 --model dgcnn_part
```

Note: Use 4x NVIDIA 3090Ti GPUs for optimal performance due to **random** augmentation strategies. Both **random mixing** and **masking** prove to be effective techniques.

### Pre-trained & Fine-tuned Checkpoints
All released checkpoints and training logs are available on [Google Drive](https://drive.google.com/drive/folders/1T_UAmEwyEVrJxmijnNLcAJRy2nZk5Pln):

| Task | Dataset | Backbone | Reported Metric | Drive Subfolder |
|---|---|---|---|---|
| Pre-training (Linear SVM) | ShapeNet -> MN40 / MN10 / ScanObjectNN | DGCNN (Part) | 91.9% / 95.3% / 85.2% | `Pretrain_DGCNN_Part` |
| Fine-tuning (Classification) | ModelNet40 | DGCNN | 93.4% OA | `Finetune_ModelNet40_DGCNN` |
| Fine-tuning (Part Segmentation) | ShapeNetPart | DGCNN | 94.5% Acc / 85.6% Ins. mIoU | `Finetune_ShapeNetPart_DGCNN` |

## 4. Downstream Tasks

### 4.1. 3D Object Classification 
Run the following command to fine-tune the DGCNN model for 3D object classification on ModelNet40:
```
CUDA_VISIBLE_DEVICES=0,1 python ./downstream/classification/main.py --exp exp --batch_size 96 --lr 0.0001 \
--world_size 2 --pretrain_path ./output/pretrain/dgcnn_cls/exp/models/checkpoint_best.pth.tar \
--master_port 12345
```

### 4.2. 3D Object Part Segmentation
Run the following command to fine-tune the DGCNN model for part segmentation on the ShapeNetPart dataset:
```
CUDA_VISIBLE_DEVICES=0 python ./downstream/segmentation/main_partseg.py --exp exp --batch_size 32 --epoch 350 --lr 0.003 \
--world_size 1 --pretrain_path ./output/pretrain/dgcnn_part/exp/models/checkpoint_best.pth.tar \
--master_port 12345 --scheduler Step
```

### 4.3. Few-shot Learning
Use the following command to evaluate the performance of the DGCNN model in a few-shot learning setup on the ModelNet40 dataset:
```
CUDA_VISIBLE_DEVICES=0 python eval_fewshot.py \
--pretrain_path ./output/pretrain/dgcnn_cls/exp/models/checkpoint_best.pth.tar \
--k_way 5 --m_shot 10 --n_runs 10 --dataset modelnet40
```

### 4.4. Zero-shot Learning
Run the following command to test the DGCNN model in a zero-shot learning scenario:
```
CUDA_VISIBLE_DEVICES=0 python test.py
```

## Citation
If you find our work useful in your research, please consider giving a star ⭐ and citing:
```bibtex
@article{xiao2025ccpoint,
  title={CCPoint: Contrasting Corrupted Point Clouds for Self-Supervised Representation Learning},
  author={Xiao, Xiaoyang and Du, Shaoyi and Tian, Zhiqiang and Liu, Meiqin and Zheng, Xinhu},
  journal={IEEE Transactions on Multimedia},
  volume={27},
  pages={8131--8144},
  year={2025},
  publisher={IEEE},
  doi={10.1109/TMM.2025.3604890}
}
```

## Acknowledgements
Our code borrows heavily from [CrossPoint](https://github.com/MohamedAfham/CrossPoint) repository. We thank the authors of CrossPoint for releasing their code.

## License
This repository is released under MIT License.
